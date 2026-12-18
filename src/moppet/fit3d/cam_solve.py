"""Shape-free multi-view camera solver (per-view K, R, t in template-head world frame).

Solves per-view intrinsics (f_i, cx_i, cy_i) and extrinsics (R_i, t_i) from input images
and foreground masks only (no ground-truth cameras):
  1. RootSIFT mutual-NN matching + USAC_MAGSAC Fundamental matrix on the strongest overlapping
     seed pair, followed by Kruppa singular-value focal initialization and cheirality check.
  2. Tight-crop DINOv2-Large (Apache-2.0, local cache) coarse matching + multi-focal EPnP
     RANSAC to register wide-baseline views (e.g. profile, back) onto the 3D point cloud.
  3. Coarse-to-fine GPU plane-homography multi-channel specular-robust ZNCC matching
     ([highpass gray, opponent R-G, opponent B-G, low-weight gray]) to build dense sub-pixel
     multi-view tracks without glossy-pore shift or semi-transparent hair bias.
  4. Exact analytical Schur-complement Levenberg-Marquardt Bundle Adjustment solving
     per-view (f_i, cx_i, cy_i, R_i, t_i) and 3D points X_j jointly, with Schur-inverse
     focal uncertainty estimation (focal_sigma_px).
  5. Metric scale & world-frame registration (Z up, metres, front -Y) to the generic MPFB2
     template head via triangulated MediaPipe 478 landmarks + trimmed Sim(3) ICP.

Public API (contract v1):
    solve(images: dict[str, np.ndarray BGR],
          masks: dict[str, np.ndarray bool],
          prior: dict | None = None) -> dict[str, dict]
"""
from __future__ import annotations

import json
import pathlib
import tempfile
from typing import Any

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]

_DINO_CACHE: Any = None


def _get_dinov2(device: str = "cuda"):
    global _DINO_CACHE
    if _DINO_CACHE is None:
        from transformers import AutoModel

        _DINO_CACHE = AutoModel.from_pretrained(
            "facebook/dinov2-large", local_files_only=True
        ).to(device).eval()
    return _DINO_CACHE


def _default_prior() -> dict[str, Any]:
    """Load generic unwarped MPFB2 template head & landmark map (no subject GT)."""
    candidates = [
        ROOT / "runs" / "vela_marr" / "01_base",
        ROOT / "out" / "A_gt_2001" / "01_base",
    ]
    for base_dir in candidates:
        npz_p = base_dir / "base_hd_head.npz"
        lm_p = base_dir / "landmark_map.json"
        if npz_p.exists() and lm_p.exists():
            d = np.load(npz_p, allow_pickle=True)
            lm = json.loads(lm_p.read_text(encoding="utf-8"))
            return dict(
                verts=d["verts"].astype(np.float64),
                faces=d["faces"].astype(np.int64),
                head_weight=d["head_weight"].astype(np.float64),
                landmark_map=lm,
            )
    return {}


def _find_mediapipe_model() -> pathlib.Path | None:
    try:
        from moppet.core.paths import find_mediapipe_face_model

        p = find_mediapipe_face_model()
        if p and pathlib.Path(p).exists():
            return pathlib.Path(p)
    except Exception:
        pass
    for p in ROOT.rglob("face_landmarker*.task"):
        return p
    return None


def _detect_mediapipe_2d(img_bgr: np.ndarray, model_path: pathlib.Path | None) -> np.ndarray | None:
    if model_path is None or not model_path.exists():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_faces=1,
        )
        detector = mp_vision.FaceLandmarker.create_from_options(opts)
        rgb = np.ascontiguousarray(img_bgr[..., ::-1])
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)
        if res.face_landmarks:
            h, w = img_bgr.shape[:2]
            return np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float64)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Feature maps & GPU multi-channel ZNCC
# ---------------------------------------------------------------------------

def _make_feat_tensor(img_bgr: np.ndarray, device: str) -> torch.Tensor:
    """4-channel wide-baseline descriptor: [highpass_gray, (R-G), (B-G), low-weight gray]."""
    f = img_bgr.astype(np.float32) / 255.0
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    hp = g - cv2.GaussianBlur(g, (0, 0), 4.0)
    rg = f[..., 2] - f[..., 1]
    bg = f[..., 0] - f[..., 1]
    arr = np.stack([hp * 2.5, rg * 3.0, bg * 3.0, g * 0.4], axis=0)
    return torch.tensor(arr, dtype=torch.float32, device=device)[None]


def _make_chroma_tensor(img_bgr: np.ndarray, device: str) -> torch.Tensor:
    """Specular-free + zero-SSS surface descriptor: [hp(lin_G-lin_B), lin_G-lin_B, hp(lin_B)].

    Linear (G-B) cancels additive white specular exactly while avoiding Red-channel Subsurface
    Scattering (SSS) depth shift at grazing angles; high-pass Blue adds crisp surface pore detail.
    """
    x = img_bgr.astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    b, g = lin[..., 0], lin[..., 1]
    gb = g - b
    hp_gb = gb - cv2.GaussianBlur(gb, (0, 0), 3.0)
    hp_b = b - cv2.GaussianBlur(b, (0, 0), 3.0)
    arr = np.stack([hp_gb * 4.0, gb * 2.0, hp_b * 2.0], axis=0)
    return torch.tensor(arr, dtype=torch.float32, device=device)[None]


def _make_blur_tensor(img_bgr: np.ndarray, device: str) -> torch.Tensor:
    """Smoothed 4-channel descriptor (sigma=2.5) so coarse step=4 search never jumps over narrow peaks."""
    b = cv2.GaussianBlur(img_bgr, (0, 0), 2.5)
    return _make_feat_tensor(b, device)


def _sample_mc(im_t: torch.Tensor, uv: torch.Tensor, W: int, H: int) -> torch.Tensor:
    C = im_t.shape[1]
    g = torch.stack([uv[..., 0] / (W - 1) * 2.0 - 1.0, uv[..., 1] / (H - 1) * 2.0 - 1.0], -1)
    o = torch.nn.functional.grid_sample(
        im_t, g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="border"
    )[0, :, :, 0]
    return o.T.reshape(*uv.shape[:-1], C)


def _est_normals(X: np.ndarray, cams_C: list[np.ndarray], k: int = 16) -> np.ndarray:
    tree = cKDTree(X)
    nrms = np.zeros_like(X, dtype=np.float64)
    cmean = np.mean(cams_C, axis=0)
    kk = min(k, len(X))
    for i in range(len(X)):
        _, nb = tree.query(X[i], k=kk)
        pts = X[nb] - X[nb].mean(0)
        _, _, vt = np.linalg.svd(pts, full_matrices=False)
        nm = vt[-1]
        if np.dot(nm, cmean - X[i]) < 0:
            nm = -nm
        nrms[i] = nm
    return nrms


def _homography_jac(
    X: np.ndarray,
    nrms: np.ndarray,
    u_src: np.ndarray,
    K1: np.ndarray,
    R1: np.ndarray,
    t1: np.ndarray,
    K2: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    C1 = -R1.T @ t1
    K1_inv = np.linalg.inv(K1)
    offs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    rays = np.concatenate([u_src[:, None, :] + offs[None], np.ones((len(X), 3, 1))], -1) @ K1_inv.T @ R1
    num = ((X - C1[None]) * nrms).sum(1)[:, None]
    den = (rays * nrms[:, None, :]).sum(-1)
    den = np.where(np.abs(den) < 1e-4, -1e-4, den)
    Pp = C1[None, None, :] + rays * (num / den)[..., None]
    Pc2 = Pp @ R2.T + t2
    z = np.where(np.abs(Pc2[..., 2:3]) < 1e-4, 1e-4, Pc2[..., 2:3])
    uv2 = (Pc2 @ K2.T)[..., :2] / z
    A = np.stack([uv2[:, 1] - uv2[:, 0], uv2[:, 2] - uv2[:, 0]], axis=-1)
    return uv2[:, 0], A


def _grid_zncc_mc(
    f_src: torch.Tensor,
    f_dst: torch.Tensor,
    W1: int,
    H1: int,
    W2: int,
    H2: int,
    u_src: np.ndarray,
    uv_cen: np.ndarray,
    A_arr: np.ndarray,
    rad: float,
    step: float,
    half: int = 7,
    subpix: bool = False,
    chunk: int = 400,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(u_src)
    if N == 0:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.float32), np.zeros(0, np.float32)
    oo = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
    oy, ox = torch.meshgrid(oo, oo, indexing="ij")
    off = torch.stack([ox.ravel(), oy.ravel()], -1)
    sv = np.arange(-rad, rad + 1e-6, step, dtype=np.float32)
    M_s = len(sv)
    sy, sx = np.meshgrid(sv, sv, indexing="ij")
    shifts = torch.tensor(np.stack([sx.ravel(), sy.ravel()], -1), device=device)
    out_uv = np.zeros((N, 2), np.float64)
    out_sc = np.zeros(N, np.float32)
    out_sh = np.zeros(N, np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        nc_ = c1 - c0
        u1_t = torch.tensor(u_src[c0:c1], dtype=torch.float32, device=device)
        ia = _sample_mc(f_src, u1_t[:, None, :] + off[None], W1, H1)
        a = (ia - ia.mean(1, keepdim=True)).reshape(nc_, -1)
        an = a.norm(dim=1) + 1e-6
        A_t = torch.tensor(A_arr[c0:c1], dtype=torch.float32, device=device)
        rel_t = torch.einsum("nij,pj->npi", A_t, off)
        cen_t = torch.tensor(uv_cen[c0:c1], dtype=torch.float32, device=device)
        scores = torch.empty((nc_, len(shifts)), device=device)
        for i0 in range(0, len(shifts), 24):
            sh = shifts[i0 : i0 + 24]
            ib = _sample_mc(f_dst, cen_t[:, None, None, :] + sh[None, :, None, :] + rel_t[:, None, :, :], W2, H2)
            b = (ib - ib.mean(2, keepdim=True)).reshape(nc_, len(sh), -1)
            bn = b.norm(dim=-1) + 1e-6
            scores[:, i0 : i0 + len(sh)] = (a[:, None, :] * b).sum(-1) / (an[:, None] * bn)
        mx, arg = scores.max(1)
        best_uv = cen_t + shifts[arg]
        sharp = mx - scores.median(1).values
        if subpix and M_s >= 3:
            grid = scores.view(nc_, M_s, M_s)
            iy = (arg // M_s).clamp(1, M_s - 2)
            ix = (arg % M_s).clamp(1, M_s - 2)
            bi = torch.arange(nc_, device=device)
            c_v = grid[bi, iy, ix]
            dx = 0.5 * (grid[bi, iy, ix - 1] - grid[bi, iy, ix + 1]) / (
                grid[bi, iy, ix - 1] - 2.0 * c_v + grid[bi, iy, ix + 1] - 1e-9
            )
            dy = 0.5 * (grid[bi, iy - 1, ix] - grid[bi, iy + 1, ix]) / (
                grid[bi, iy - 1, ix] - 2.0 * c_v + grid[bi, iy + 1, ix] - 1e-9
            )
            ok_int = (arg // M_s > 0) & (arg // M_s < M_s - 1) & (arg % M_s > 0) & (arg % M_s < M_s - 1)
            best_uv = best_uv + torch.stack(
                [
                    torch.where(ok_int, dx.clamp(-0.6, 0.6), torch.zeros_like(dx)) * step,
                    torch.where(ok_int, dy.clamp(-0.6, 0.6), torch.zeros_like(dy)) * step,
                ],
                -1,
            )
        out_uv[c0:c1] = best_uv.cpu().numpy()
        out_sc[c0:c1] = mx.cpu().numpy()
        out_sh[c0:c1] = sharp.cpu().numpy()
    return out_uv, out_sc, out_sh


def _match_points_mc(
    f_ts: list[torch.Tensor],
    shapes: list[tuple[int, int]],
    masks_u8: list[np.ndarray],
    X: np.ndarray,
    nrms: np.ndarray,
    u_src: np.ndarray,
    src_i: int,
    dst_i: int,
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    rad_c: float = 48,
    step_c: float = 4,
    ncc_thr: float = 0.72,
    sharp_thr: float = 0.16,
    half: int = 7,
    device: str = "cuda",
    blur_ts: list[torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H1, W1 = shapes[src_i]
    H2, W2 = shapes[dst_i]
    K1, R1, t1 = Ks[src_i], Rs[src_i], ts[src_i]
    K2, R2, t2 = Ks[dst_i], Rs[dst_i], ts[dst_i]
    C2 = -R2.T @ t2
    uv2_0, A = _homography_jac(X, nrms, u_src, K1, R1, t1, K2, R2, t2)
    v2 = C2[None] - X
    v2 /= np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), 1e-12)
    detA = np.abs(A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0])
    pad = rad_c + half + 8
    Pc2 = X @ R2.T + t2
    ok = (
        (Pc2[:, 2] > 0.05)
        & ((nrms * v2).sum(1) > 0.12)
        & (detA > 0.12)
        & (detA < 5.0)
        & (uv2_0[:, 0] > pad)
        & (uv2_0[:, 0] < W2 - pad)
        & (uv2_0[:, 1] > pad)
        & (uv2_0[:, 1] < H2 - pad)
    )
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return idx, np.zeros((0, 2), np.float64), np.zeros(0, np.float32)
    if step_c > 1:
        c_src = blur_ts[src_i] if blur_ts is not None else f_ts[src_i]
        c_dst = blur_ts[dst_i] if blur_ts is not None else f_ts[dst_i]
        uv_c, _, _ = _grid_zncc_mc(
            c_src, c_dst, W1, H1, W2, H2, u_src[idx], uv2_0[idx], A[idx],
            rad=rad_c, step=step_c, half=11, device=device,
        )
        uv_1, _, sh_1 = _grid_zncc_mc(
            f_ts[src_i], f_ts[dst_i], W1, H1, W2, H2, u_src[idx], uv_c, A[idx],
            rad=step_c + 2, step=1, half=half, subpix=True, device=device,
        )
    else:
        uv_1, _, sh_1 = _grid_zncc_mc(
            f_ts[src_i], f_ts[dst_i], W1, H1, W2, H2, u_src[idx], uv2_0[idx], A[idx],
            rad=rad_c, step=1, half=half, subpix=True, device=device,
        )
    uv_2, sc_2, _ = _grid_zncc_mc(
        f_ts[src_i], f_ts[dst_i], W1, H1, W2, H2, u_src[idx], uv_1, A[idx],
        rad=0.6, step=0.15, half=half, subpix=True, device=device,
    )
    # Require matched pixel to fall inside dst foreground mask
    xi = np.clip(np.round(uv_2[:, 0]).astype(int), 0, W2 - 1)
    yi = np.clip(np.round(uv_2[:, 1]).astype(int), 0, H2 - 1)
    in_mask = masks_u8[dst_i][yi, xi] > 0
    good = in_mask & (sc_2 > ncc_thr) & (sh_1 > sharp_thr)
    return idx[good], uv_2[good], sc_2[good]


# ---------------------------------------------------------------------------
# Analytical Schur-Complement Levenberg-Marquardt Bundle Adjustment
# ---------------------------------------------------------------------------

def _skew_batch(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v), dtype=np.float64)
    return np.stack(
        [
            np.stack([z, -v[:, 2], v[:, 1]], -1),
            np.stack([v[:, 2], z, -v[:, 0]], -1),
            np.stack([-v[:, 1], v[:, 0], z], -1),
        ],
        axis=1,
    )


def _schur_ba(
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    shapes: list[tuple[int, int]],
    X: np.ndarray,
    obs_c: np.ndarray,
    obs_p: np.ndarray,
    obs_uv: np.ndarray,
    free_pp: bool = False,
    huber: float = 0.5,
    pp_sigma: float = 100.0,
    iters: int = 60,
    balance_cams: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, list[float]]:
    M = len(Ks)
    N = len(X)
    O = len(obs_c)
    fs = np.array([0.5 * (K[0, 0] + K[1, 1]) for K in Ks], np.float64)
    cxs = np.array([K[0, 2] for K in Ks], np.float64)
    cys = np.array([K[1, 2] for K in Ks], np.float64)
    W0s = np.array([s[1] * 0.5 for s in shapes], np.float64)
    H0s = np.array([s[0] * 0.5 for s in shapes], np.float64)
    Rm = [R.astype(np.float64).copy() for R in Rs]
    tm = [t.astype(np.float64).copy() for t in ts]
    Pts = X.astype(np.float64).copy()

    # Scale gauge: ||t_1|| = 1 (when M >= 2)
    scale_cam = 1 if M > 1 else 0
    if scale_cam > 0:
        sc = max(float(np.linalg.norm(tm[scale_cam])), 1e-9)
        tm = [t / sc for t in tm]
        Pts = Pts / sc

    # Optional per-camera balance weights so wide-baseline cameras with fewer tracks have equal vote
    cw = np.ones(O, np.float64)
    if balance_cams:
        cnts = np.bincount(obs_c, minlength=M).astype(np.float64)
        ref_c = float(np.median(cnts[cnts > 0])) if np.any(cnts > 0) else 1.0
        cam_w = np.clip(ref_c / np.maximum(cnts, 1.0), 0.25, 12.0)
        cw = cam_w[obs_c]

    nc_list = [1 + (2 if free_pp else 0) + (0 if i == 0 else 6) for i in range(M)]
    off = np.cumsum([0] + nc_list)
    nc = int(off[-1])
    lam = 1e-2

    def eval_res(fs_, cxs_, cys_, Rm_, tm_, Pts_):
        r = np.empty((O, 2), np.float64)
        Pc = np.empty((O, 3), np.float64)
        for i in range(M):
            sel = obs_c == i
            if not np.any(sel):
                continue
            P = Pts_[obs_p[sel]] @ Rm_[i].T + tm_[i]
            Pc[sel] = P
            z = np.maximum(P[:, 2], 1e-3)
            r[sel, 0] = fs_[i] * P[:, 0] / z + cxs_[i] - obs_uv[sel, 0]
            r[sel, 1] = fs_[i] * P[:, 1] / z + cys_[i] - obs_uv[sel, 1]
        return r, Pc

    def cost_of(r, Pc_, cxs_, cys_):
        e = np.hypot(r[:, 0], r[:, 1])
        ok_z = Pc_[:, 2] > 1e-2
        c = float((cw * np.where(ok_z, np.where(e <= huber, 0.5 * e * e, huber * (e - 0.5 * huber)), 0.0)).sum())
        if free_pp:
            c += 0.5 * float((((cxs_ - W0s) / pp_sigma) ** 2 + ((cys_ - H0s) / pp_sigma) ** 2).sum())
        return c

    r, Pc = eval_res(fs, cxs, cys, Rm, tm, Pts)
    cur_cost = cost_of(r, Pc, cxs, cys)
    S_last = None

    for _ in range(iters):
        e = np.hypot(r[:, 0], r[:, 1])
        w = cw * np.where(Pc[:, 2] > 1e-2, np.where(e <= huber, 1.0, huber / np.maximum(e, 1e-12)), 0.0)
        Hcc = np.zeros((nc, nc), np.float64)
        gc = np.zeros(nc, np.float64)
        Hpp = np.zeros((N, 3, 3), np.float64)
        gp = np.zeros((N, 3), np.float64)
        Hcp = np.zeros((nc, N, 3), np.float64)

        for i in range(M):
            sel = obs_c == i
            if not np.any(sel):
                continue
            P = Pc[sel]
            z = np.maximum(P[:, 2], 1e-3)
            invz = 1.0 / z
            invz2 = invz * invz
            x, y = P[:, 0], P[:, 1]
            fi = fs[i]
            K_o = len(P)
            JPc = np.zeros((K_o, 2, 3), np.float64)
            JPc[:, 0, 0] = fi * invz
            JPc[:, 0, 2] = -fi * x * invz2
            JPc[:, 1, 1] = fi * invz
            JPc[:, 1, 2] = -fi * y * invz2
            nci = nc_list[i]
            Jc = np.zeros((K_o, 2, nci), np.float64)
            col = 0
            Jc[:, 0, col] = fi * x * invz
            Jc[:, 1, col] = fi * y * invz
            col += 1
            if free_pp:
                Jc[:, 0, col] = 1.0
                Jc[:, 1, col + 1] = 1.0
                col += 2
            if i > 0:
                Jc[:, :, col : col + 3] = np.einsum("kij,kjl->kil", JPc, -_skew_batch(P))
                Jc[:, :, col + 3 : col + 6] = JPc
            Jp = np.einsum("kij,jl->kil", JPc, Rm[i])
            wi = w[sel]
            ri = r[sel]
            pid = obs_p[sel]
            s0, s1 = off[i], off[i + 1]
            Jc_w = Jc * wi[:, None, None]
            Jp_w = Jp * wi[:, None, None]
            Hcc[s0:s1, s0:s1] += np.einsum("kij,kil->jl", Jc_w, Jc)
            gc[s0:s1] += np.einsum("kij,ki->j", Jc_w, ri)
            np.add.at(Hpp, pid, np.einsum("kij,kil->kjl", Jp_w, Jp))
            np.add.at(gp, pid, np.einsum("kij,ki->kj", Jp_w, ri))
            hcp_k = np.einsum("kij,kil->kjl", Jc_w, Jp)
            for cl in range(nci):
                np.add.at(Hcp[s0 + cl], pid, hcp_k[:, cl, :])

        if scale_cam > 0:
            t1_u = tm[scale_cam] / max(float(np.linalg.norm(tm[scale_cam])), 1e-12)
            t1_s = off[scale_cam] + (3 if free_pp else 1) + 3
            Hcc[t1_s : t1_s + 3, t1_s : t1_s + 3] += 1e3 * np.outer(t1_u, t1_u)
        if free_pp:
            inv_s2 = 1.0 / (pp_sigma * pp_sigma)
            for i in range(M):
                p0_ = off[i] + 1
                Hcc[p0_, p0_] += inv_s2
                gc[p0_] += (cxs[i] - W0s[i]) * inv_s2
                Hcc[p0_ + 1, p0_ + 1] += inv_s2
                gc[p0_ + 1] += (cys[i] - H0s[i]) * inv_s2

        Hcc_d = Hcc + lam * np.diag(np.maximum(np.diag(Hcc), 1e-6))
        Hpp_d = (
            Hpp
            + lam * (np.eye(3)[None] * np.maximum(Hpp.diagonal(axis1=1, axis2=2).mean(1, keepdims=True)[:, :, None], 1e-6))
            + 1e-8 * np.eye(3)[None]
        )
        Hpp_inv = np.linalg.inv(Hpp_d)
        Y = np.einsum("cni,nij->cnj", Hcp, Hpp_inv)
        S_raw = Hcc - np.einsum("cnj,dnj->cd", Y, Hcp)
        S = Hcc_d - np.einsum("cnj,dnj->cd", Y, Hcp)
        rhs = -(gc - np.einsum("cnj,nj->c", Y, gp))
        try:
            dc = np.linalg.solve(S, rhs)
        except np.linalg.LinAlgError:
            lam = min(lam * 10.0, 1e6)
            continue
        dp = np.einsum("nij,nj->ni", Hpp_inv, -(gp + np.einsum("c,cni->ni", dc, Hcp)))

        fs_n, cxs_n, cys_n = fs.copy(), cxs.copy(), cys.copy()
        Rm_n, tm_n = [R.copy() for R in Rm], [t.copy() for t in tm]
        for i in range(M):
            dci = dc[off[i] : off[i + 1]]
            col = 0
            fs_n[i] = float(np.clip(fs[i] * np.exp(np.clip(dci[col], -0.4, 0.4)), 500.0, 25000.0))
            col += 1
            if free_pp:
                cxs_n[i] += float(np.clip(dci[col], -100.0, 100.0))
                cys_n[i] += float(np.clip(dci[col + 1], -100.0, 100.0))
                col += 2
            if i > 0:
                dR, _ = cv2.Rodrigues(dci[col : col + 3])
                Rm_n[i] = dR @ Rm[i]
                tm_n[i] = dR @ tm[i] + dci[col + 3 : col + 6]
        Pts_n = Pts + dp
        if scale_cam > 0:
            sc_n = max(float(np.linalg.norm(tm_n[scale_cam])), 1e-9)
            tm_n = [t / sc_n for t in tm_n]
            Pts_n = Pts_n / sc_n
        r_n, Pc_n = eval_res(fs_n, cxs_n, cys_n, Rm_n, tm_n, Pts_n)
        nc_cost = cost_of(r_n, Pc_n, cxs_n, cys_n)
        if nc_cost < cur_cost:
            fs, cxs, cys, Rm, tm, Pts, r, Pc = fs_n, cxs_n, cys_n, Rm_n, tm_n, Pts_n, r_n, Pc_n
            rel = (cur_cost - nc_cost) / max(cur_cost, 1e-12)
            cur_cost = nc_cost
            lam = max(lam * 0.3, 1e-7)
            S_last = S_raw
            if rel < 1e-10:
                break
        else:
            lam = min(lam * 5.0, 1e6)

    Km = [np.array([[fs[i], 0.0, cxs[i]], [0.0, fs[i], cys[i]], [0.0, 0.0, 1.0]], np.float64) for i in range(M)]
    errs = np.hypot(r[:, 0], r[:, 1])
    focal_sigmas = []
    try:
        # Robust pixel noise variance estimate from MAD of residuals
        sig2 = max(float((np.median(errs) / 0.6745) ** 2), 1e-4)
        cov = np.linalg.pinv(S_last if S_last is not None else S) * sig2
        for i in range(M):
            focal_sigmas.append(float(fs[i] * np.sqrt(max(cov[off[i], off[i]], 0.0))))
    except Exception:
        focal_sigmas = [float("nan")] * M
    return Km, Rm, tm, Pts, errs, focal_sigmas


# ---------------------------------------------------------------------------
# DINOv2 tight-crop features & RootSIFT matching
# ---------------------------------------------------------------------------

def _rootsift_detect(gray: np.ndarray, mask_u8: np.ndarray, nfeatures: int = 40000) -> tuple[np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.004)
    kp, ds = sift.detectAndCompute(gray, mask_u8)
    if ds is None or len(kp) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)
    ds = np.sqrt(ds / (ds.sum(axis=1, keepdims=True) + 1e-7))
    pts = np.array([k.pt for k in kp], dtype=np.float64)
    return pts, ds.astype(np.float32)


def _match_rootsift(
    pa: np.ndarray, da: np.ndarray, pb: np.ndarray, db: np.ndarray, ratio: float = 0.85, device: str = "cuda"
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if len(pa) < 12 or len(pb) < 12:
        return np.zeros((0, 2)), np.zeros((0, 2)), None
    ta = torch.tensor(da, device=device)
    tb = torch.tensor(db, device=device)
    idx01, r01 = [], []
    for s0 in range(0, len(ta), 4096):
        dist = torch.cdist(ta[s0 : s0 + 4096], tb)
        v, ix = dist.topk(2, dim=1, largest=False)
        idx01.append(ix[:, 0].cpu().numpy())
        r01.append((v[:, 0] / (v[:, 1] + 1e-7)).cpu().numpy())
    idx01 = np.concatenate(idx01)
    r01 = np.concatenate(r01)
    idx10 = np.concatenate(
        [torch.cdist(tb[s0 : s0 + 4096], ta).argmin(1).cpu().numpy() for s0 in range(0, len(tb), 4096)]
    )
    ok = (r01 < ratio) & (idx10[idx01] == np.arange(len(ta)))
    p0, p1 = pa[ok], pb[idx01[ok]]
    if len(p0) < 12:
        return np.zeros((0, 2)), np.zeros((0, 2)), None
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.0, 0.9999, 10000)
    if F is None or mask is None or F.shape != (3, 3):
        return np.zeros((0, 2)), np.zeros((0, 2)), None
    m = mask.ravel().astype(bool)
    return p0[m], p1[m], F


def _dino_tight_features(
    img_bgr: np.ndarray, mask_u8: np.ndarray, model: Any, device: str = "cuda", sz: int = 896
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    H, W = img_bgr.shape[:2]
    ys, xs = np.nonzero(mask_u8 > 0)
    if len(xs) < 16:
        x0, y0, x1, y1 = 0, 0, W, H
    else:
        x0, x1 = max(0, int(xs.min()) - 20), min(W, int(xs.max()) + 20)
        y0, y1 = max(0, int(ys.min()) - 20), min(H, int(ys.max()) + 20)
        s = max(x1 - x0, y1 - y0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        x0, y0 = int(max(0, cx - s * 0.5)), int(max(0, cy - s * 0.5))
        x1, y1 = int(min(W, x0 + s)), int(min(H, y0 + s))
    G = sz // 14
    cr = cv2.resize(img_bgr[y0:y1, x0:x1, ::-1].copy(), (sz, sz), interpolation=cv2.INTER_AREA)
    mr = cv2.resize(mask_u8[y0:y1, x0:x1], (G, G), interpolation=cv2.INTER_NEAREST) > 0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    t_im = (torch.from_numpy(cr).permute(2, 0, 1).float().to(device)[None] / 255.0 - mean) / std
    with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16):
        f = torch.nn.functional.normalize(model(pixel_values=t_im).last_hidden_state[0, 1:].float(), dim=-1)
    gy, gx = np.mgrid[0:G, 0:G]
    pts = np.column_stack([x0 + (gx.ravel() + 0.5) * (x1 - x0) / G, y0 + (gy.ravel() + 0.5) * (y1 - y0) / G])
    return f, torch.from_numpy(mr.ravel()).to(device), pts


def _dino_match_pair(
    fa: torch.Tensor, ma: torch.Tensor, pa: np.ndarray,
    fb: torch.Tensor, mb: torch.Tensor, pb: np.ndarray,
    sim_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ia = torch.nonzero(ma)[:, 0]
    ib = torch.nonzero(mb)[:, 0]
    if len(ia) == 0 or len(ib) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    sim = fa[ia] @ fb[ib].T
    va, m01 = sim.max(1)
    _, m10 = sim.max(0)
    mut = (m10[m01] == torch.arange(len(ia), device=fa.device)) & (va > sim_thr)
    return (
        pa[ia[mut].cpu().numpy()],
        pb[ib[m01[mut]].cpu().numpy()],
        va[mut].cpu().numpy(),
    )


def _kruppa_init_pair(
    F01: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    W0: int,
    H0: int,
    W1: int,
    H1: int,
    im0: np.ndarray | None = None,
    im1: np.ndarray | None = None,
    prior: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize (K0, K1, R1, t1, X01) along the 1D Kruppa curve of F01.

    When MediaPipe landmarks and generic template head are available, picks the point along
    the exact F01 Kruppa curve whose triangulated 3D face matches human head aspect ratio
    (eliminating 2-view depth-stretch local minima before shape-free 3-view BA runs).
    """
    cx0, cy0 = W0 * 0.5, H0 * 0.5
    cx1, cy1 = W1 * 0.5, H1 * 0.5
    s0, s1 = max(W0, H0), max(W1, H1)

    def _best_f1_for_f0(f0: float) -> tuple[float, float]:
        K0_ = np.array([[f0, 0.0, cx0], [0.0, f0, cy0], [0.0, 0.0, 1.0]])
        FK0 = F01 @ K0_
        bf1 = (1e9, f0)
        for f1 in np.linspace(1.0 * s1, 4.2 * s1, 65):
            K1_ = np.array([[f1, 0.0, cx1], [0.0, f1, cy1], [0.0, 0.0, 1.0]])
            sv = np.linalg.svd(K1_.T @ FK0, compute_uv=False)
            v = (sv[0] - sv[1]) / (sv[0] + sv[1] + 1e-12)
            if v < bf1[0]:
                bf1 = (v, float(f1))
        return bf1

    def _decomp(f0: float, f1: float, q0_pts: np.ndarray, q1_pts: np.ndarray):
        K0_ = np.array([[f0, 0.0, cx0], [0.0, f0, cy0], [0.0, 0.0, 1.0]])
        K1_ = np.array([[f1, 0.0, cx1], [0.0, f1, cy1], [0.0, 0.0, 1.0]])
        E = K1_.T @ F01 @ K0_
        U, _, Vt = np.linalg.svd(E)
        if np.linalg.det(U) < 0:
            U[:, -1] *= -1
        if np.linalg.det(Vt) < 0:
            Vt[-1, :] *= -1
        W_m = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        u0 = np.column_stack([(q0_pts[:, 0] - cx0) / f0, (q0_pts[:, 1] - cy0) / f0])
        u1 = np.column_stack([(q1_pts[:, 0] - cx1) / f1, (q1_pts[:, 1] - cy1) / f1])
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        bc = (-1, None, None, None)
        for R in (U @ W_m @ Vt, U @ W_m.T @ Vt):
            for t in (U[:, 2], -U[:, 2]):
                Xh = cv2.triangulatePoints(P0, np.hstack([R, t[:, None]]), u0.T, u1.T)
                X = (Xh[:3] / np.where(np.abs(Xh[3]) < 1e-9, 1e-9, Xh[3])).T
                c = int(((X[:, 2] > 0.05) & ((X @ R.T + t)[:, 2] > 0.05)).sum())
                if c > bc[0]:
                    bc = (c, R, t, X)
        _, R1_, t1_, X_ = bc
        t1_ = t1_ / max(float(np.linalg.norm(t1_)), 1e-12)
        return K0_, K1_, R1_, t1_, X_

    # Try template aspect-ratio selection along the exact F01 Kruppa curve
    f0_i, f1_i = None, None
    if im0 is not None and im1 is not None and prior and "verts" in prior and "landmark_map" in prior:
        mp_m = _find_mediapipe_model()
        lm0 = _detect_mediapipe_2d(im0, mp_m)
        lm1 = _detect_mediapipe_2d(im1, mp_m)
        if lm0 is not None and lm1 is not None and len(lm0) >= 468 and len(lm1) >= 468:
            lm_map = prior["landmark_map"]
            fi = np.asarray(lm_map["face_idx"], np.int64)
            bc = np.asarray(lm_map["bary"], np.float64)
            hit = np.asarray(lm_map["ray_hit"], bool)
            n_lm = min(len(fi), len(lm0), len(lm1))
            P_tmpl = (prior["verts"][prior["faces"][fi[:n_lm]]] * bc[:n_lm, :, None]).sum(1)
            sub_n = min(200, len(p0))
            best_a = (1e9, 2.2 * s0, 2.2 * s1)
            for f0 in np.linspace(1.3 * s0, 4.0 * s0, 28):
                _, f1 = _best_f1_for_f0(float(f0))
                K0_, K1_, R1_, t1_, _ = _decomp(float(f0), f1, p0[:sub_n], p1[:sub_n])
                P_lm = _triangulate_multi([lm0[:n_lm], lm1[:n_lm]], [K0_, K1_], [np.eye(3), R1_], [np.zeros(3), t1_])
                ok = hit[:n_lm] & (P_lm[:, 2] > 0.05) & ((P_lm @ R1_.T + t1_)[:, 2] > 0.05)
                if ok.sum() < 50:
                    continue
                sc_, Rg_, tg_ = _umeyama_sim3(P_lm[ok], P_tmpl[ok])
                err_mm = float(np.median(np.linalg.norm(sc_ * (P_lm[ok] @ Rg_.T) + tg_ - P_tmpl[ok], axis=1))) * 1000.0
                if err_mm < best_a[0]:
                    best_a = (err_mm, float(f0), f1)
            if best_a[0] < 30.0:
                f0_i, f1_i = best_a[1], best_a[2]

    if f0_i is None:
        best = (1e9, 2.2 * s0, 2.2 * s1)
        for f0 in np.linspace(1.0 * s0, 4.2 * s0, 65):
            v, f1 = _best_f1_for_f0(float(f0))
            if v < best[0]:
                best = (v, float(f0), f1)
        f0_i, f1_i = best[1], best[2]

    return _decomp(f0_i, f1_i, p0, p1)


# ---------------------------------------------------------------------------
# Stage 3: Metric world-frame registration (template head Sim(3))
# ---------------------------------------------------------------------------

def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float((X * X).sum() / len(src))
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _triangulate_multi(
    uvs: list[np.ndarray], Ks: list[np.ndarray], Rs: list[np.ndarray], ts: list[np.ndarray]
) -> np.ndarray:
    """Linear DLT multi-view triangulation for (L, 2) correspondences across >=2 views."""
    L = len(uvs[0])
    Ps = [K @ np.hstack([R, t[:, None]]) for K, R, t in zip(Ks, Rs, ts)]
    X = np.zeros((L, 3), np.float64)
    for k in range(L):
        rows = []
        for P, uv in zip(Ps, uvs):
            u, v = uv[k]
            rows.append(u * P[2] - P[0])
            rows.append(v * P[2] - P[1])
        A = np.stack(rows, axis=0)
        _, _, vt = np.linalg.svd(A)
        Xh = vt[-1]
        X[k] = Xh[:3] / (Xh[3] if abs(Xh[3]) > 1e-12 else 1e-12)
    return X


def scale_from_iris(
    imgs_bgr: list[np.ndarray],
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    lm_views: list[tuple[int, np.ndarray]] | None = None,
    iris_mm: float = 11.7,
) -> tuple[float | None, dict[str, Any]]:
    """Estimate metric scale (metres per BA unit) from binocular human iris diameter prior.

    Uses full-resolution MediaPipe 478 iris ring landmarks (468..477) triangulated across
    >=2 front-facing views, combining both eyes' horizontal & vertical iris diameters
    measured at their triangulated 3D eye depths against the adult HVID prior (11.7 mm).
    Returns (s_iris, diagnostics_dict), or (None, {}) if <2 face views with iris landmarks.
    """
    if lm_views is None:
        mp_model = _find_mediapipe_model()
        lm_views = []
        for i, im in enumerate(imgs_bgr):
            pts2 = _detect_mediapipe_2d(im, mp_model)
            if pts2 is not None and len(pts2) >= 478:
                lm_views.append((i, pts2))
    else:
        lm_views = [(i, p) for i, p in lm_views if len(p) >= 478]

    if len(lm_views) < 2:
        return None, {}

    use_idx = [vi for vi, _ in lm_views[:2]]
    use_uvs = [p[:478] for _, p in lm_views[:2]]
    P = _triangulate_multi(
        use_uvs, [Ks[i] for i in use_idx], [Rs[i] for i in use_idx], [ts[i] for i in use_idx]
    )
    # Pick the most frontal view (largest horizontal outer-eye span in pixels) for pixel-radius readout
    best_v = max(
        range(len(use_idx)),
        key=lambda k: float(np.linalg.norm(use_uvs[k][33] - use_uvs[k][263])),
    )
    vi = use_idx[best_v]
    uv = use_uvs[best_v]
    f_v = 0.5 * (float(Ks[vi][0, 0]) + float(Ks[vi][1, 1]))

    eye_diams_ba = []
    for cid, i0, i1, i2, i3 in ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477)):
        Pc = P[cid] @ Rs[vi].T + ts[vi]
        if Pc[2] <= 0.05:
            continue
        d_px = 0.5 * (
            float(np.linalg.norm(uv[i0] - uv[i2])) + float(np.linalg.norm(uv[i1] - uv[i3]))
        )
        if d_px > 5.0:
            eye_diams_ba.append(d_px * float(Pc[2]) / max(f_v, 1.0))

    if not eye_diams_ba:
        return None, {}

    d_iris_ba = float(np.mean(eye_diams_ba))
    ipd_ba = float(np.linalg.norm(P[468] - P[473]))
    s_iris = (float(iris_mm) * 1e-3) / max(d_iris_ba, 1e-9)
    return float(s_iris), {
        "iris_mm_prior": float(iris_mm),
        "eye_diams_ba": [float(x) for x in eye_diams_ba],
        "d_iris_ba": d_iris_ba,
        "ipd_ba": ipd_ba,
        "ipd_mm_at_iris_scale": float(ipd_ba * s_iris * 1000.0),
    }


def _register_to_template_world(
    names: list[str],
    imgs_bgr: list[np.ndarray],
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    X_ba: np.ndarray,
    prior: dict[str, Any],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find Sim(3) (s, R_g, t_g) mapping BA world frame -> template head world frame (Z up, metres, front -Y)."""
    V_tmpl = prior.get("verts")
    F_tmpl = prior.get("faces")
    lm_map = prior.get("landmark_map")
    mp_model = _find_mediapipe_model()

    # Detect MediaPipe 478 landmarks on all views that show a face
    lm_views = []
    for i, im in enumerate(imgs_bgr):
        pts2 = _detect_mediapipe_2d(im, mp_model)
        if pts2 is not None and len(pts2) >= 468:
            lm_views.append((i, pts2))

    # Build 3D template landmarks if available
    s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)
    if len(lm_views) >= 1 and V_tmpl is not None and lm_map is not None:
        fi = np.asarray(lm_map["face_idx"], np.int64)
        bc = np.asarray(lm_map["bary"], np.float64)
        hit = np.asarray(lm_map["ray_hit"], bool)
        n_lm = min(len(fi), *(len(p) for _, p in lm_views))
        P_tmpl = (V_tmpl[F_tmpl[fi[:n_lm]]] * bc[:n_lm, :, None]).sum(1)

        # Use clean 2-view MediaPipe triangulation (full forehead-to-chin coverage -> unbiased pitch & scale!),
        # falling back to BA-cloud lookup only if <2 views have MediaPipe detections.
        P_ba = None
        ok = np.zeros(n_lm, bool)
        if len(lm_views) >= 2:
            use_idx = [vi for vi, _ in lm_views[:2]]
            use_uvs = [p[:n_lm] for _, p in lm_views[:2]]
            P_ba = _triangulate_multi(
                use_uvs, [Ks[i] for i in use_idx], [Rs[i] for i in use_idx], [ts[i] for i in use_idx]
            )
            ok = hit[:n_lm].copy()
            for vi, uv in zip(use_idx, use_uvs):
                Pc = P_ba @ Rs[vi].T + ts[vi]
                pr = (Pc @ Ks[vi].T)[:, :2] / np.maximum(Pc[:, 2:3], 1e-4)
                ok &= (Pc[:, 2] > 0.05) & (np.linalg.norm(pr - uv, axis=1) < 25.0)
        elif len(X_ba) >= 200:
            vi0, uv0 = lm_views[0]
            uv0 = uv0[:n_lm]
            Pc0 = X_ba @ Rs[vi0].T + ts[vi0]
            ok_x = Pc0[:, 2] > 0.05
            X0_ok = X_ba[ok_x]
            u0_ok = (Pc0[ok_x] @ Ks[vi0].T)[:, :2] / Pc0[ok_x, 2:3]
            if len(u0_ok) >= 50:
                dd_x, ii_x = cKDTree(u0_ok).query(uv0, k=min(4, len(u0_ok)))
                near_x = (dd_x[:, 0] < 22.0) & hit[:n_lm]
                if near_x.sum() >= 60:
                    w_x = 1.0 / (dd_x[near_x] + 1.0)
                    w_x /= w_x.sum(1, keepdims=True)
                    P_ba = np.zeros((n_lm, 3), np.float64)
                    P_ba[near_x] = (X0_ok[ii_x[near_x]] * w_x[..., None]).sum(1)
                    ok = near_x

        if P_ba is not None and ok.sum() >= 30:
            # Use full frontal bony/facial landmarks (eyes/brows/nose/cheeks/chin) for unbiased metric pose
            rigid = ok & (np.abs(P_tmpl[:, 0]) < 0.068) & (P_tmpl[:, 2] > 1.50) & (P_tmpl[:, 2] < 1.67)
            use_m = rigid if rigid.sum() >= 40 else ok
            src_lm = P_ba[use_m]
            dst_lm = P_tmpl[use_m]
            s_tot, R_tot, t_tot = _umeyama_sim3(src_lm, dst_lm)
            keep = np.ones(len(src_lm), bool)
            for _ in range(4):
                err = np.linalg.norm(s_tot * (src_lm @ R_tot.T) + t_tot - dst_lm, axis=1)
                keep_c = err <= np.percentile(err, 75)
                if keep_c.sum() >= 25:
                    keep = keep_c
                    s_tot, R_tot, t_tot = _umeyama_sim3(src_lm[keep], dst_lm[keep])

            # Inverse-variance fusion with binocular iris-diameter metric prior (sigma_iris ~ 4%, sigma_head ~ 7% -> 0.75 / 0.25)
            s_iris, _ = scale_from_iris(imgs_bgr, Ks, Rs, ts, lm_views=lm_views, iris_mm=11.7)
            if s_iris is not None and 0.80 <= (s_iris / max(s_tot, 1e-9)) <= 1.25:
                s_fused = float(np.exp(0.75 * np.log(s_iris) + 0.25 * np.log(s_tot)))
                mu_s = src_lm[keep].mean(axis=0)
                mu_d = dst_lm[keep].mean(axis=0)
                s_tot = s_fused
                t_tot = mu_d - s_tot * (R_tot @ mu_s)

    return float(s_tot), R_tot, t_tot


def _solve_back_view_silhouette(
    mask_raw: np.ndarray,
    prior: dict[str, Any],
    ref_focal: float = 3800.0,
) -> dict[str, Any]:
    """Solve a silhouette-only rear camera in template-head world frame (Z up, metres, front -Y).

    Used strictly for views with zero face overlap (e.g. 03-05-back-head) AFTER the multi-view
    face rig is locked and frozen, so rear hair occlusion can never corrupt the face views.
    """
    from scipy.optimize import minimize

    H, W = mask_raw.shape[:2]
    V_tmpl = prior.get("verts")
    hw_tmpl = prior.get("head_weight")
    if V_tmpl is None or hw_tmpl is None:
        # Fallback canonical back camera
        R_b = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
        C_b = np.array([0.0, 0.65, 1.60])
        K_b = np.array([[ref_focal, 0.0, W * 0.5], [0.0, ref_focal, H * 0.5], [0.0, 0.0, 1.0]])
        return dict(K=K_b.tolist(), R=R_b.tolist(), t=(-R_b @ C_b).tolist(), width=int(W), height=int(H), focal_sigma_px=500.0)

    # Use upper torso/neck + head vertices from template (rear silhouette has head+hair on top and clean neck/shoulders below)
    hd_mask = V_tmpl[:, 2] > 1.38
    V_sub = V_tmpl[hd_mask]
    if len(V_sub) > 2500:
        V_sub = V_sub[np.linspace(0, len(V_sub) - 1, 2500, dtype=int)]
    # Downsample mask to 256x256 for fast silhouette IoU optimization
    sz = 256
    sx, sy = sz / float(W), sz / float(H)
    m_small = cv2.resize((mask_raw > 0).astype(np.uint8), (sz, sz), interpolation=cv2.INTER_NEAREST) > 0
    ys_m, xs_m = np.nonzero(m_small)
    if len(xs_m) < 50:
        R_b = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
        C_b = np.array([0.0, 0.65, 1.60])
        K_b = np.array([[ref_focal, 0.0, W * 0.5], [0.0, ref_focal, H * 0.5], [0.0, 0.0, 1.0]])
        return dict(K=K_b.tolist(), R=R_b.tolist(), t=(-R_b @ C_b).tolist(), width=int(W), height=int(H), focal_sigma_px=500.0)

    # Distance transform outside target mask so silhouette alignment has smooth gradients
    dt_out = cv2.distanceTransform((~m_small).astype(np.uint8), cv2.DIST_L2, 3)
    hc = np.array([0.0, float(V_sub[:, 1].mean()), 1.58])

    def _rot_back(dy_d: float, pi_d: float, ro_d: float) -> np.ndarray:
        ya = np.radians(180.0 + dy_d)
        pi = np.radians(pi_d)
        ro = np.radians(ro_d)
        fwd = np.array([-np.sin(ya) * np.cos(pi), np.cos(ya) * np.cos(pi), np.sin(pi)])
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= max(float(np.linalg.norm(right)), 1e-12)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        if abs(ro) > 1e-6:
            Rr, _ = cv2.Rodrigues(np.array([0.0, 0.0, ro]))
            R = Rr @ R
        return R

    def _loss(p: np.ndarray) -> float:
        dy_d, pi_d, ro_d, tx, ty, tz = p
        if abs(dy_d) > 25 or abs(pi_d) > 20 or abs(ro_d) > 15 or tz < 0.35 or tz > 1.25:
            return 1e9
        R = _rot_back(dy_d, pi_d, ro_d)
        t = np.array([tx, ty, tz]) - R @ hc
        Pc = V_sub @ R.T + t
        if (Pc[:, 2] < 0.1).any():
            return 1e9
        u = (ref_focal * Pc[:, 0] / Pc[:, 2] + W * 0.5) * sx
        v = (ref_focal * Pc[:, 1] / Pc[:, 2] + H * 0.5) * sy
        in_img = (u >= 0) & (u < sz - 1) & (v >= 0) & (v < sz - 1)
        if in_img.sum() < 200:
            return 1e9
        ui = np.clip(np.round(u[in_img]).astype(int), 0, sz - 1)
        vi = np.clip(np.round(v[in_img]).astype(int), 0, sz - 1)
        # Projected head/neck MUST lie inside the mask (dt_out == 0) AND fill the lower/central region!
        out_pen = float(np.mean(dt_out[vi, ui] ** 2))
        proj_m = np.zeros((sz, sz), np.uint8)
        proj_m[vi, ui] = 1
        proj_m = cv2.dilate(proj_m, np.ones((5, 5), np.uint8)) > 0
        inter = float((proj_m & m_small).sum())
        union = float((proj_m | m_small).sum())
        iou = inter / max(union, 1.0)
        return (1.0 - iou) * 100.0 + out_pen * 0.5

    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.65], dtype=np.float64)
    best_g = (1e18, x0)
    for tz_ in (0.48, 0.62, 0.80, 1.00):
        for ty_ in (-0.04, 0.0, 0.04):
            val = _loss(np.array([0.0, 0.0, 0.0, 0.0, ty_, tz_]))
            if val < best_g[0]:
                best_g = (val, np.array([0.0, 0.0, 0.0, 0.0, ty_, tz_]))
    simp = np.tile(best_g[1], (7, 1))
    for i, st in enumerate([10.0, 8.0, 6.0, 0.03, 0.03, 0.12]):
        simp[i + 1, i] += st
    res = minimize(_loss, best_g[1], method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 400})
    dy_d, pi_d, ro_d, tx, ty, tz = res.x
    R_b = _rot_back(dy_d, pi_d, ro_d)
    t_b = np.array([tx, ty, tz]) - R_b @ hc
    K_b = np.array([[ref_focal, 0.0, W * 0.5], [0.0, ref_focal, H * 0.5], [0.0, 0.0, 1.0]])
    return dict(K=K_b.tolist(), R=R_b.tolist(), t=t_b.tolist(), width=int(W), height=int(H), focal_sigma_px=500.0)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def solve(
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray] | None = None,
    prior: dict[str, Any] | None = None,
    *,
    device: str | None = None,
    verbose: bool = False,
) -> dict[str, dict[str, Any]]:
    """Solve per-view cameras (K, R, t) from BGR images and foreground bool masks.

    Returns dict[view_name, {"K": 3x3 list, "R": 3x3 list, "t": 3 list,
                             "width": int, "height": int, "focal_sigma_px": float}]
    in the template-head world frame (Z up, metres, front -Y), OpenCV convention x_c = R x + t.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    names = list(images.keys())
    M_all = len(names)
    if M_all < 2:
        raise ValueError("cam_solve.solve requires at least 2 views")

    imgs_bgr = [images[n] for n in names]
    shapes = [(im.shape[0], im.shape[1]) for im in imgs_bgr]
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs_bgr]
    masks_u8 = []
    for i, n in enumerate(names):
        if masks and n in masks and masks[n] is not None:
            m = (np.asarray(masks[n]) > 0).astype(np.uint8)
        else:
            m = np.ones(shapes[i], np.uint8)
        masks_u8.append(cv2.erode(m, np.ones((9, 9), np.uint8)))

    f_ts = [_make_feat_tensor(im, dev) for im in imgs_bgr]
    c_ts = [_make_chroma_tensor(im, dev) for im in imgs_bgr]
    b_ts = [_make_blur_tensor(im, dev) for im in imgs_bgr]

    # 1. RootSIFT across all views -> pick strongest seed pair
    sift_pts, sift_ds = [], []
    for g, m in zip(grays, masks_u8):
        p, d = _rootsift_detect(g, m)
        sift_pts.append(p)
        sift_ds.append(d)

    best_pair = (-1, 0, 1, None, None, None)
    pair_sift: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i in range(M_all):
        for j in range(i + 1, M_all):
            pa, pb, Fij = _match_rootsift(sift_pts[i], sift_ds[i], sift_pts[j], sift_ds[j], device=dev)
            if Fij is not None and len(pa) >= 20:
                pair_sift[(i, j)] = (pa, pb, Fij)
                if len(pa) > best_pair[0]:
                    best_pair = (len(pa), i, j, pa, pb, Fij)

    if best_pair[0] < 20:
        raise RuntimeError(f"Insufficient RootSIFT matches across views (best={best_pair[0]})")

    _, i0, i1, p0, p1, F01 = best_pair
    if verbose:
        print(f"[cam_solve] seed pair: {names[i0]} <-> {names[i1]} ({len(p0)} MAGSAC inliers)")

    # Initialize seed pair with aspect-ratio-guided Kruppa + cheirality
    prior_dict = prior if prior is not None else _default_prior()
    K0, K1, R1, t1, X01 = _kruppa_init_pair(
        F01, p0, p1, shapes[i0][1], shapes[i0][0], shapes[i1][1], shapes[i1][0],
        im0=imgs_bgr[i0], im1=imgs_bgr[i1], prior=prior_dict,
    )
    okX = (X01[:, 2] > 0.05) & (X01[:, 2] < 40.0) & ((X01 @ R1.T + t1)[:, 2] > 0.05)
    X01, p0, p1 = X01[okX], p0[okX], p1[okX]

    # Maintain ordered list of registered original view indices
    reg_orig = [i0, i1]
    Ks = [K0, K1]
    Rs = [np.eye(3, dtype=np.float64), R1]
    ts = [np.zeros(3, dtype=np.float64), t1]
    reg_shapes = [shapes[i0], shapes[i1]]
    reg_fts = [f_ts[i0], f_ts[i1]]
    reg_cts = [c_ts[i0], c_ts[i1]]
    reg_bts = [b_ts[i0], b_ts[i1]]
    reg_masks = [masks_u8[i0], masks_u8[i1]]

    # Track table: X_cur (N,3) + observations in local registered camera indices (0..len(reg)-1)
    N_cur = len(X01)
    X_cur = X01.copy()
    obs_c = np.concatenate([np.zeros(N_cur, int), np.ones(N_cur, int)])
    obs_p = np.concatenate([np.arange(N_cur), np.arange(N_cur)])
    obs_uv = np.vstack([p0, p1])

    # Run 2-view BA to clean initial cloud before registering wide-baseline views
    Ks, Rs, ts, X_cur, errs, f_sigmas = _schur_ba(
        Ks, Rs, ts, reg_shapes, X_cur, obs_c, obs_p, obs_uv, free_pp=False, huber=1.0
    )

    # Precompute tight-crop DINOv2 features for all views
    dino_model = _get_dinov2(dev)
    dino_feats = [_dino_tight_features(imgs_bgr[i], masks_u8[i], dino_model, device=dev) for i in range(M_all)]

    def _pnp_multifocal(X_pts: np.ndarray, u_pts: np.ndarray, Wu: int, Hu: int, reproj: float = 35.0):
        best_pnp = (-1, 1e9, None, None, None, None)
        if len(X_pts) < 6:
            return best_pnp
        cv2.setRNGSeed(42)
        for f_mult in (1.3, 1.8, 2.4, 3.1):
            ft = f_mult * max(Wu, Hu)
            Kt = np.array([[ft, 0.0, Wu * 0.5], [0.0, ft, Hu * 0.5], [0.0, 0.0, 1.0]])
            ok_p, rv, tv, inl = cv2.solvePnPRansac(
                X_pts, u_pts, Kt, None, iterationsCount=2000, reprojectionError=reproj, flags=cv2.SOLVEPNP_EPNP
            )
            if ok_p and inl is not None and len(inl) >= 6:
                R_, _ = cv2.Rodrigues(rv)
                Pc_ = X_pts[inl.ravel()] @ R_.T + tv.ravel()
                pr_ = (Pc_ @ Kt.T)[:, :2] / np.maximum(Pc_[:, 2:3], 1e-4)
                med_e = float(np.median(np.linalg.norm(pr_ - u_pts[inl.ravel()], axis=1)))
                if len(inl) > best_pnp[0] or (len(inl) == best_pnp[0] and med_e < best_pnp[1]):
                    best_pnp = (len(inl), med_e, ft, R_, tv.ravel(), inl.ravel())
        return best_pnp

    def _decompose_F_with_f0(F01_: np.ndarray, f0_try: float, p0_: np.ndarray, p1_: np.ndarray):
        W0, H0 = reg_shapes[0][1], reg_shapes[0][0]
        W1, H1 = reg_shapes[1][1], reg_shapes[1][0]
        cx0, cy0, cx1, cy1 = W0 * 0.5, H0 * 0.5, W1 * 0.5, H1 * 0.5
        K0_ = np.array([[f0_try, 0.0, cx0], [0.0, f0_try, cy0], [0.0, 0.0, 1.0]])
        FK0 = F01_ @ K0_
        best_f1 = (1e9, f0_try)
        for f1 in np.linspace(0.9 * max(W1, H1), 4.5 * max(W1, H1), 73):
            K1_ = np.array([[f1, 0.0, cx1], [0.0, f1, cy1], [0.0, 0.0, 1.0]])
            sv = np.linalg.svd(K1_.T @ FK0, compute_uv=False)
            v = (sv[0] - sv[1]) / (sv[0] + sv[1] + 1e-12)
            if v < best_f1[0]:
                best_f1 = (v, float(f1))
        f1_try = best_f1[1]
        K1_ = np.array([[f1_try, 0.0, cx1], [0.0, f1_try, cy1], [0.0, 0.0, 1.0]])
        E = K1_.T @ F01_ @ K0_
        U, _, Vt = np.linalg.svd(E)
        if np.linalg.det(U) < 0:
            U[:, -1] *= -1
        if np.linalg.det(Vt) < 0:
            Vt[-1, :] *= -1
        W_m = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        q0 = np.column_stack([(p0_[:, 0] - cx0) / f0_try, (p0_[:, 1] - cy0) / f0_try])
        q1 = np.column_stack([(p1_[:, 0] - cx1) / f1_try, (p1_[:, 1] - cy1) / f1_try])
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        bc = (-1, None, None, None)
        for R in (U @ W_m @ Vt, U @ W_m.T @ Vt):
            for t in (U[:, 2], -U[:, 2]):
                Xh = cv2.triangulatePoints(P0, np.hstack([R, t[:, None]]), q0.T, q1.T)
                X = (Xh[:3] / np.where(np.abs(Xh[3]) < 1e-9, 1e-9, Xh[3])).T
                c = int(((X[:, 2] > 0.05) & ((X @ R.T + t)[:, 2] > 0.05)).sum())
                if c > bc[0]:
                    bc = (c, R, t, X)
        _, R1_, t1_, X_ = bc
        t1_ = t1_ / max(float(np.linalg.norm(t1_)), 1e-12)
        return K0_, K1_, R1_, t1_, X_

    # 2. Incrementally register remaining views (only keep views that achieve solid geometric lock!)
    unreg = [i for i in range(M_all) if i not in reg_orig]
    while unreg:
        best_cand = None
        for u_idx in unreg:
            fu, mu, pu = dino_feats[u_idx]
            X_pnp_list, u_pnp_list, best_anchor = [], [], (0, -1)
            for loc_i, orig_i in enumerate(reg_orig):
                fr, mr, pr = dino_feats[orig_i]
                ur_d, uu_d, _ = _dino_match_pair(fr, mr, pr, fu, mu, pu, sim_thr=0.44)
                if len(ur_d) < 6:
                    continue
                sel_r = obs_c == loc_i
                pts_r = obs_uv[sel_r]
                pids_r = obs_p[sel_r]
                if len(pts_r) < 8:
                    continue
                dd, ii = cKDTree(pts_r).query(ur_d)
                near = dd < 45.0
                if near.sum() > best_anchor[0]:
                    best_anchor = (int(near.sum()), loc_i)
                if near.sum() > 0:
                    X_pnp_list.append(X_cur[pids_r[ii[near]]])
                    u_pnp_list.append(uu_d[near])
            n_tot = sum(len(a) for a in X_pnp_list)
            if best_cand is None or n_tot > best_cand[0]:
                best_cand = (n_tot, u_idx, best_anchor[1], X_pnp_list, u_pnp_list)

        n_tot, u_idx, anchor_loc, X_pnp_list, u_pnp_list = best_cand
        unreg.remove(u_idx)
        Hu, Wu = shapes[u_idx]
        if n_tot < 12 or anchor_loc < 0:
            if verbose:
                print(f"[cam_solve] skipping {names[u_idx]} (only {n_tot} DINO->3D matches; no reliable 3D overlap)")
            continue

        # When registering the 3rd view (len(reg_orig)==2), test multiple f0 values along the
        # exact F01 Kruppa curve so a 2-view depth stretch (e.g. narrow 17deg seed + 78deg profile)
        # cannot cause PnP / ZNCC to reject true wide-baseline matches!
        pnp_res = _pnp_multifocal(np.vstack(X_pnp_list).astype(np.float64), np.vstack(u_pnp_list).astype(np.float64), Wu, Hu, reproj=40.0)
        best_2v = (pnp_res[0], -pnp_res[1], pnp_res, Ks, Rs, ts, X_cur)
        if len(reg_orig) == 2 and len(X_cur) == len(p0):
            # Re-collect matched (pid, uv_u) pairs so we can re-evaluate X01(f0_try) cleanly
            fu, mu, pu = dino_feats[u_idx]
            pid_pnp_l, uv_pnp_l = [], []
            for loc_i, orig_i in enumerate(reg_orig):
                fr, mr, pr_d = dino_feats[orig_i]
                ur_d, uu_d, _ = _dino_match_pair(fr, mr, pr_d, fu, mu, pu, sim_thr=0.44)
                if len(ur_d) < 6:
                    continue
                sel_r = obs_c == loc_i
                pts_r, pids_r = obs_uv[sel_r], obs_p[sel_r]
                dd_r, ii_r = cKDTree(pts_r).query(ur_d)
                near_r = dd_r < 45.0
                if near_r.sum() > 0:
                    pid_pnp_l.append(pids_r[ii_r[near_r]])
                    uv_pnp_l.append(uu_d[near_r])
            if pid_pnp_l:
                pids_all = np.concatenate(pid_pnp_l)
                uvs_all = np.vstack(uv_pnp_l).astype(np.float64)
                for m_f0 in (1.8, 2.7, 3.6):
                    K0s, K1s, R1s, t1s, X01s = _decompose_F_with_f0(F01, m_f0 * max(reg_shapes[0]), p0, p1)
                    cand_p = _pnp_multifocal(X01s[pids_all], uvs_all, Wu, Hu, reproj=35.0)
                    key_c = (cand_p[0], -cand_p[1])
                    if key_c > (best_2v[0], best_2v[1]):
                        best_2v = (cand_p[0], -cand_p[1], cand_p, [K0s, K1s], [np.eye(3), R1s], [np.zeros(3), t1s], X01s)
        pnp_res, Ks, Rs, ts, X_cur = best_2v[2], best_2v[3], best_2v[4], best_2v[5], best_2v[6]
        if pnp_res[0] < 10:
            if verbose:
                print(f"[cam_solve] skipping {names[u_idx]} (DINO PnP inliers={pnp_res[0]}/{n_tot})")
            continue
        fu_init, Ru_init, tu_init = pnp_res[2], pnp_res[3], pnp_res[4]

        # Try ZNCC from BOTH anchor_loc and all registered views (smoothed coarse pyramid rad_c=72, step_c=4!)
        new_loc = len(reg_orig)
        K_try = Ks + [np.array([[fu_init, 0.0, Wu * 0.5], [0.0, fu_init, Hu * 0.5], [0.0, 0.0, 1.0]])]
        R_try = Rs + [Ru_init]
        t_try = ts + [tu_init]
        sh_try = reg_shapes + [shapes[u_idx]]
        ft_try = reg_fts + [f_ts[u_idx]]
        bt_try = reg_bts + [b_ts[u_idx]]
        mk_try = reg_masks + [masks_u8[u_idx]]

        cams_C = [-R.T @ t for R, t in zip(Rs, ts)]
        nrms = _est_normals(X_cur, cams_C)
        # Gather ZNCC hits from best anchor (and fallback to other registered views if needed)
        hit_pids_all, uv_new_all = [], []
        src_order = [anchor_loc] + [k for k in range(len(reg_orig)) if k != anchor_loc]
        for src_loc in src_order:
            sel_src = obs_c == src_loc
            pids_src = obs_p[sel_src]
            uv_src = obs_uv[sel_src]
            if len(pids_src) < 20:
                continue
            i_hit, uv_new, _ = _match_points_mc(
                ft_try, sh_try, mk_try, X_cur[pids_src], nrms[pids_src], uv_src,
                src_loc, new_loc, K_try, R_try, t_try, rad_c=72, step_c=4, ncc_thr=0.66, sharp_thr=0.14,
                half=7, device=dev, blur_ts=bt_try,
            )
            if len(i_hit) > 0:
                hit_pids_all.append(pids_src[i_hit])
                uv_new_all.append(uv_new)
            if sum(len(a) for a in hit_pids_all) >= 60:
                break

        hit_pids = np.concatenate(hit_pids_all) if hit_pids_all else np.zeros(0, int)
        uv_new = np.vstack(uv_new_all) if hit_pids_all else np.zeros((0, 2), np.float64)
        if len(hit_pids) > 0:
            _, uniq_i = np.unique(hit_pids, return_index=True)
            hit_pids, uv_new = hit_pids[uniq_i], uv_new[uniq_i]

        pnp2 = _pnp_multifocal(X_cur[hit_pids], uv_new, Wu, Hu, reproj=12.0)

        # If wide-baseline profile still has <35 inliers (e.g. 75-85deg baseline where raw DINO PnP is ~15deg off),
        # use Face-DINO vertical + nose-tip silhouette horizontal snap + 6-angle yaw sweep with unblurred ZNCC!
        if pnp2[0] < 35 and len(reg_orig) == 2 and len(X_cur) == len(p0):
            mp_m_w = _find_mediapipe_model()
            lm0_w = _detect_mediapipe_2d(imgs_bgr[reg_orig[0]], mp_m_w)
            lm1_w = _detect_mediapipe_2d(imgs_bgr[reg_orig[1]], mp_m_w)
            fmk1_w = reg_masks[1].copy()
            if lm1_w is not None and len(lm1_w) >= 468:
                fmk_tmp = np.zeros(reg_shapes[1], np.uint8)
                cv2.fillConvexPoly(fmk_tmp, cv2.convexHull(lm1_w.astype(np.float32)).astype(np.int32), 1)
                k_dw = np.zeros((161, 161), np.uint8)
                k_dw[80:, :] = 1
                fmk1_w = cv2.dilate(fmk_tmp, k_dw) & reg_masks[1]
            f1_fd, mk1_fd, pt1_fd = _dino_tight_features(imgs_bgr[reg_orig[1]], fmk1_w, dino_model, device=dev)
            fu, mu, pu = dino_feats[u_idx]
            u1d, uud, _ = _dino_match_pair(f1_fd, mk1_fd, pt1_fd, fu, mu, pu, sim_thr=0.38)
            sel1 = obs_c == 1
            pts1, pids1 = obs_uv[sel1], obs_p[sel1]
            dd1, ii1 = cKDTree(pts1).query(u1d) if len(u1d) >= 6 else (np.array([]), np.array([]))
            near1 = dd1 < 45.0
            mk_u_raw = (np.asarray(masks[names[u_idx]]) > 0).astype(np.uint8) if (masks and names[u_idx] in masks and masks[names[u_idx]] is not None) else masks_u8[u_idx]
            mask_cx_u = float(np.nonzero(mk_u_raw)[1].mean()) if mk_u_raw.any() else Wu * 0.5
            for m_f0 in (3.6, 2.7, 1.8):
                K0s, K1s, R1s, t1s, X01s = _decompose_F_with_f0(F01, m_f0 * max(reg_shapes[0]), p0, p1)
                if near1.sum() < 8:
                    continue
                X_pw = X01s[pids1[ii1[near1]]]
                u1_pw = u1d[near1]
                u_pw = uud[near1]
                f2_w = 2.0 * max(Wu, Hu)
                K2_w = np.array([[f2_w, 0.0, Wu * 0.5], [0.0, f2_w, Hu * 0.5], [0.0, 0.0, 1.0]])
                cv2.setRNGSeed(42)
                ok_dw, rv_dw, tv_dw, inl_dw = cv2.solvePnPRansac(
                    X_pw, u_pw, K2_w, None, iterationsCount=5000, reprojectionError=35.0, flags=cv2.SOLVEPNP_EPNP
                )
                if not ok_dw or inl_dw is None or len(inl_dw) < 8:
                    continue
                R2_w0, _ = cv2.Rodrigues(rv_dw)
                t2_w0 = tv_dw.ravel()
                inl_w = inl_dw.ravel()
                X_inw, u1_inw, u_inw = X_pw[inl_w], u1_pw[inl_w], u_pw[inl_w]
                cen_w = np.median(X_inw, axis=0)
                dv1 = np.abs(u1_inw[:, 1:2] - u1_inw[:, 1:2].T)
                dv2 = np.abs(u_inw[:, 1:2] - u_inw[:, 1:2].T)
                v_rat = float(np.median((dv2 / np.maximum(dv1, 1.0))[dv1 > 100])) if (dv1 > 100).any() else 1.0
                v_rat = float(np.clip(v_rat, 0.4, 2.5))
                C1_w = -R1s.T @ t1s
                d1_w = float(np.linalg.norm(cen_w - C1_w))
                d2_w = f2_w / max((K1s[0, 0] / max(d1_w, 1e-4)) * v_rat, 1e-4)
                face_right = float(np.median(u_inw[:, 0])) > mask_cx_u
                X_nose_w = None
                if lm0_w is not None and lm1_w is not None:
                    X_nose_w = _triangulate_multi([lm0_w[1:2], lm1_w[1:2]], [K0s, K1s], [np.eye(3), R1s], [np.zeros(3), t1s])[0]
                nr_s = _est_normals(X01s, [np.zeros(3), C1_w])
                # Deterministic orbital yaw hypotheses around cam1 vertical axis PLUS Face-DINO PnP yaw perturbations!
                rot_cands = []
                for ang_o in (76.0, -76.0, 64.0, -64.0, 84.0, -84.0, 52.0, -52.0):
                    Ry_o, _ = cv2.Rodrigues(np.array([0.0, 1.0, 0.0]) * np.radians(ang_o))
                    rot_cands.append((f"orbit={ang_o:+.0f}", Ry_o @ R1s))
                for dyaw in (0.0, 14.0, -14.0, 7.0, -7.0, 20.0, -20.0):
                    Ry_w, _ = cv2.Rodrigues(np.array([0.0, 1.0, 0.0]) * np.radians(dyaw))
                    rot_cands.append((f"dyaw={dyaw:+.0f}", R2_w0 @ Ry_w.T))
                for tag_r, R_cw in rot_cands:
                    C_cw = cen_w - d2_w * R_cw[2]
                    t_cw = -R_cw @ C_cw
                    Pd_w = X_inw @ R_cw.T + t_cw
                    ud_pw = (Pd_w @ K2_w.T)[:, :2] / np.maximum(Pd_w[:, 2:3], 1e-4)
                    du_w = np.median(u_inw - ud_pw, axis=0)
                    t_cw[0] += du_w[0] / f2_w * d2_w
                    t_cw[1] += du_w[1] / f2_w * d2_w
                    if X_nose_w is not None:
                        Pn_w = X_nose_w @ R_cw.T + t_cw
                        if Pn_w[2] > 0.1:
                            un_w = (Pn_w @ K2_w.T)[:2] / Pn_w[2]
                            row_w = int(np.clip(round(un_w[1]), 0, Hu - 1))
                            xs_rw = np.flatnonzero(mk_u_raw[max(0, row_w - 15) : min(Hu, row_w + 16)].any(axis=0))
                            if len(xs_rw) > 0:
                                x_ew = float(xs_rw[-1] if face_right else xs_rw[0])
                                t_cw[0] += (x_ew - un_w[0]) / f2_w * Pn_w[2]
                    ih_s, uvn_s, _ = _match_points_mc(
                        ft_try, sh_try, mk_try, X01s[pids1], nr_s[pids1], pts1,
                        1, new_loc, [K0s, K1s, K2_w], [np.eye(3), R1s, R_cw], [np.zeros(3), t1s, t_cw],
                        rad_c=48, step_c=2, ncc_thr=0.64, sharp_thr=0.13, half=7, device=dev,
                    )
                    if len(ih_s) >= 15:
                        cp2 = _pnp_multifocal(X01s[pids1[ih_s]], uvn_s, Wu, Hu, reproj=6.0)
                        if cp2[0] > pnp2[0]:
                            pnp2 = cp2
                            hit_pids = pids1[ih_s]
                            uv_new = uvn_s
                            Ks, Rs, ts, X_cur = [K0s, K1s], [np.eye(3), R1s], [np.zeros(3), t1s], X01s
                            if verbose:
                                print(f"  [kruppa-f0={m_f0:.1f}x {tag_r} lock] -> {cp2[0]}/{len(ih_s)} ZNCC PnP inliers (med={cp2[1]:.2f}px)")
                    if pnp2[0] >= 45:
                        break
                if pnp2[0] >= 45:
                    break

        if pnp2[0] < 12:
            if verbose:
                print(f"[cam_solve] skipping {names[u_idx]} (only {pnp2[0]}/{len(hit_pids)} ZNCC PnP inliers)")
            continue

        # Tighten wide-baseline lock before BA so PnP outliers never corrupt focal initialization!
        if (pnp2[1] > 1.0 or pnp2[0] < 80) and len(reg_orig) == 2:
            K_ref = Ks + [np.array([[pnp2[2], 0.0, Wu * 0.5], [0.0, pnp2[2], Hu * 0.5], [0.0, 0.0, 1.0]])]
            R_ref = Rs + [pnp2[3]]
            t_ref = ts + [pnp2[4]]
            nr_r = _est_normals(X_cur, [-R.T @ t for R, t in zip(Rs, ts)])
            sel1 = obs_c == 1
            p1_r, uv1_r = obs_p[sel1], obs_uv[sel1]
            ih_r, uv_r, _ = _match_points_mc(
                ft_try, sh_try, mk_try, X_cur[p1_r], nr_r[p1_r], uv1_r,
                1, new_loc, K_ref, R_ref, t_ref, rad_c=28, step_c=2, ncc_thr=0.66, sharp_thr=0.14,
                half=7, device=dev, blur_ts=bt_try,
            )
            if len(ih_r) >= 15:
                p_tight = _pnp_multifocal(X_cur[p1_r[ih_r]], uv_r, Wu, Hu, reproj=4.5)
                if p_tight[0] >= max(15, int(0.65 * pnp2[0])) and p_tight[1] <= max(3.5, pnp2[1] * 1.5):
                    pnp2 = p_tight
                    hit_pids = p1_r[ih_r]
                    uv_new = uv_r
                    if verbose:
                        print(f"  [tight lock refine] -> {p_tight[0]}/{len(ih_r)} PnP inliers (med={p_tight[1]:.2f}px)")

        # Accept new view!
        reg_orig.append(u_idx)
        Ks.append(np.array([[pnp2[2], 0.0, Wu * 0.5], [0.0, pnp2[2], Hu * 0.5], [0.0, 0.0, 1.0]]))
        Rs.append(pnp2[3])
        ts.append(pnp2[4])
        reg_shapes.append(shapes[u_idx])
        reg_fts.append(f_ts[u_idx])
        reg_cts.append(c_ts[u_idx])
        reg_bts.append(b_ts[u_idx])
        reg_masks.append(masks_u8[u_idx])

        inl_idx = pnp2[5]
        obs_c = np.concatenate([obs_c, np.full(len(inl_idx), new_loc, int)])
        obs_p = np.concatenate([obs_p, hit_pids[inl_idx]])
        obs_uv = np.vstack([obs_uv, uv_new[inl_idx]])
        if verbose:
            print(f"[cam_solve] registered {names[u_idx]} via {names[reg_orig[anchor_loc]]}: {len(inl_idx)}/{len(hit_pids)} ZNCC PnP inliers")

        # Multi-start global BA when we reach 3 views (breaks 2-view Kruppa focal local minima completely!)
        if len(reg_orig) == 3:
            best_ba = (1e18, None)
            cand_f0s = [float(Ks[0][0, 0])] + [m_ * max(reg_shapes[0]) for m_ in (1.8, 2.6, 3.5)]
            cnt3 = np.bincount(obs_p, minlength=len(X_cur)) >= 3
            m3_obs = cnt3[obs_p]
            for f0_s in cand_f0s:
                K0s, K1s, R1s, t1s, X01s = _decompose_F_with_f0(F01, f0_s, p0, p1)
                if len(X01s) != len(X_cur):
                    K_s, R_s, t_s, X_s = [k.copy() for k in Ks], [r.copy() for r in Rs], [t.copy() for t in ts], X_cur.copy()
                else:
                    p2_s = _pnp_multifocal(X01s[hit_pids[inl_idx]], uv_new[inl_idx], Wu, Hu, reproj=15.0)
                    if p2_s[0] < 10:
                        continue
                    K_s = [K0s, K1s, np.array([[p2_s[2], 0.0, Wu * 0.5], [0.0, p2_s[2], Hu * 0.5], [0.0, 0.0, 1.0]])]
                    R_s = [np.eye(3), R1s, p2_s[3]]
                    t_s = [np.zeros(3), t1s, p2_s[4]]
                    X_s = X01s.copy()
                Km, Rm, tm, Xm, em, fs_ = _schur_ba(
                    K_s, R_s, t_s, reg_shapes, X_s, obs_c, obs_p, obs_uv,
                    free_pp=False, huber=3.0, iters=70, balance_cams=False,
                )
                Km, Rm, tm, Xm, em, fs_ = _schur_ba(
                    Km, Rm, tm, reg_shapes, Xm, obs_c, obs_p, obs_uv,
                    free_pp=False, huber=0.6, iters=60, balance_cams=False,
                )
                # Reject unphysical orthographic runaway solutions (f > 5.0x or f < 0.7x image size)
                if any(K[0, 0] > 5.0 * max(sh) or K[0, 0] < 0.7 * max(sh) for K, sh in zip(Km, reg_shapes)):
                    continue
                # Score strictly on 3-view tracks so 2-view Kruppa ambiguity cannot dilute selection!
                e3 = em[m3_obs] if m3_obs.sum() >= 15 else em
                e_c2 = em[obs_c == 2]
                score = float(np.mean(np.minimum(e3, 2.0) ** 2) + 1.5 * np.mean(np.minimum(e_c2, 2.0) ** 2))
                if verbose:
                    print(f"  [multistart f0={f0_s:.0f}] -> f={[round(K[0,0],0) for K in Km]}, score3={score:.4f}, med_c2={np.median(e_c2):.3f}")
                if score < best_ba[0]:
                    best_ba = (score, (Km, Rm, tm, Xm, em, fs_))
            if best_ba[1] is not None:
                Ks, Rs, ts, X_cur, errs, f_sigmas = best_ba[1]
        else:
            Ks, Rs, ts, X_cur, errs, f_sigmas = _schur_ba(
                Ks, Rs, ts, reg_shapes, X_cur, obs_c, obs_p, obs_uv,
                free_pp=False, huber=1.5, balance_cams=True,
            )

    # 3. 3-Pass Dense Specular-Free / Zero-SSS Surface Re-Matching & Tight Schur BA!
    M_reg = len(reg_orig)
    if M_reg >= 3:
        z_dirs = [R[2] for R in Rs]
        hub = 1 if abs(float(np.dot(z_dirs[1], z_dirs[2]))) >= abs(float(np.dot(z_dirs[0], z_dirs[2]))) else 0
        other_locs = [i for i in range(M_reg) if i != hub and (obs_c == i).sum() >= 10]
        Hh, Wh = reg_shapes[hub]
        gh = grays[reg_orig[hub]].astype(np.float32) / 255.0
        mu = cv2.blur(gh, (15, 15))
        sd = np.sqrt(np.maximum(cv2.blur(gh * gh, (15, 15)) - mu * mu, 0.0))
        # Build hairline-excluding rigid face/ear/jaw mask on hub using MediaPipe (ZERO GT, 100% skin-tone agnostic!):
        # Excludes layered semi-transparent hair cards above the forehead while keeping full ear/cheek/jaw width!
        hub_skin_mk = reg_masks[hub].copy()
        lm_hub = _detect_mediapipe_2d(imgs_bgr[reg_orig[hub]], _find_mediapipe_model())
        if lm_hub is not None and len(lm_hub) >= 468:
            hull = cv2.convexHull(lm_hub.astype(np.float32)).astype(np.int32)
            fmk = np.zeros((Hh, Wh), np.uint8)
            cv2.fillConvexPoly(fmk, hull, 1)
            # Dilate moderately sideways (cheek/jaw) & downward (chin/neck), excluding hanging side hair curtains
            # and scalp bangs above the forehead!
            sx_d = max(55, int(round(Wh * 0.04)))
            sy_d = max(65, int(round(Hh * 0.045)))
            k_dil = np.zeros((2 * sy_d + 1, 2 * sx_d + 1), np.uint8)
            k_dil[sy_d:, :] = 1
            fmk = cv2.dilate(fmk, k_dil) & reg_masks[hub]
            if fmk.sum() > 10000:
                hub_skin_mk = fmk

        stride = max(8, int(round(max(Wh, Hh) / 220)))
        ys, xs = np.mgrid[60 : Hh - 60 : stride, 60 : Wh - 60 : stride]
        ys, xs = ys.ravel(), xs.ravel()
        okg = (hub_skin_mk[ys, xs] > 0) & (sd[ys, xs] > 0.008)
        u_grid = np.column_stack([xs[okg], ys[okg]]).astype(np.float64)

        for d_pass in range(3):
            Ph_ba = X_cur @ Rs[hub].T + ts[hub]
            ok_h = Ph_ba[:, 2] > 0.05
            X_ok = X_cur[ok_h]
            # Geometric hair-card rejection via local 3D plane-fit smoothness!
            if d_pass >= 1 and len(X_ok) >= 80:
                tr_r = cKDTree(X_ok)
                kk_r = min(16, len(X_ok))
                _, nb_r = tr_r.query(X_ok, k=kk_r)
                r_pl = np.empty(len(X_ok), np.float64)
                for ii_p in range(len(X_ok)):
                    q_ = X_ok[nb_r[ii_p]]
                    qc = q_ - q_.mean(0)
                    _, _, vt_ = np.linalg.svd(qc, full_matrices=False)
                    r_pl[ii_p] = abs(float(np.dot(X_ok[ii_p] - q_.mean(0), vt_[-1])))
                smooth_ok = r_pl <= max(float(np.median(r_pl)) * 2.2, 1e-4)
                if smooth_ok.sum() >= 60:
                    X_ok = X_ok[smooth_ok]

            Ph_ok = X_ok @ Rs[hub].T + ts[hub]
            p_ba = (Ph_ok @ Ks[hub].T)[:, :2] / Ph_ok[:, 2:3]
            dd, ii = cKDTree(p_ba).query(u_grid, k=min(5, len(p_ba)))
            near = dd[:, 0] < (45.0 if d_pass == 0 else 28.0)
            u_g = u_grid[near]
            dd, ii = dd[near], ii[near]
            w_idw = 1.0 / (dd + 1.0)
            w_idw /= w_idw.sum(1, keepdims=True)
            X_g = (X_ok[ii] * w_idw[..., None]).sum(1)
            Ch = -Rs[hub].T @ ts[hub]
            rays_h = (np.c_[u_g, np.ones(len(u_g))] @ np.linalg.inv(Ks[hub]).T) @ Rs[hub]
            rays_h /= np.maximum(np.linalg.norm(rays_h, axis=1, keepdims=True), 1e-12)
            X_g = Ch[None] + rays_h * (((X_g - Ch[None]) * rays_h).sum(1))[:, None]
            nrms_ok = _est_normals(X_ok, [-R.T @ t for R, t in zip(Rs, ts)])
            nrms_g = (nrms_ok[ii] * w_idw[..., None]).sum(1)
            nrms_g /= np.maximum(np.linalg.norm(nrms_g, axis=1, keepdims=True), 1e-12)

            per_cam_hits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            rad_d = (12, 4, 2)[d_pass]
            pro_lim = (8.0, 2.5, 1.5)[d_pass]
            for oi in other_locs:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(Rs[hub][2], Rs[oi][2]), -1.0, 1.0))))
                # Consistent specular-free + zero-SSS surface descriptor across ALL pairs!
                thr = 0.76 if ang < 45.0 else 0.66
                sh_t = 0.16 if ang < 45.0 else 0.13
                ih, uvh, _ = _match_points_mc(
                    reg_cts, reg_shapes, reg_masks, X_g, nrms_g, u_g,
                    hub, oi, Ks, Rs, ts, rad_c=rad_d, step_c=1, ncc_thr=thr, sharp_thr=sh_t,
                    half=7, device=dev,
                )
                if len(ih) > 0:
                    Po = X_g[ih] @ Rs[oi].T + ts[oi]
                    pro = (Po @ Ks[oi].T)[:, :2] / np.maximum(Po[:, 2:3], 1e-4)
                    oko = np.linalg.norm(pro - uvh, axis=1) < pro_lim
                    ih, uvh = ih[oko], uvh[oko]
                # Recovery widen if a wide-baseline view starved in Pass 0!
                if d_pass == 0 and len(ih) < 40:
                    ih_w, uvh_w, _ = _match_points_mc(
                        reg_cts, reg_shapes, reg_masks, X_g, nrms_g, u_g,
                        hub, oi, Ks, Rs, ts, rad_c=36, step_c=2, ncc_thr=0.64, sharp_thr=0.12,
                        half=7, device=dev, blur_ts=reg_bts,
                    )
                    if len(ih_w) > len(ih):
                        Po = X_g[ih_w] @ Rs[oi].T + ts[oi]
                        pro = (Po @ Ks[oi].T)[:, :2] / np.maximum(Po[:, 2:3], 1e-4)
                        oko = np.linalg.norm(pro - uvh_w, axis=1) < 28.0
                        if oko.sum() > len(ih):
                            ih, uvh = ih_w[oko], uvh_w[oko]
                per_cam_hits[oi] = (ih, uvh)

            has_any = np.zeros(len(u_g), bool)
            for ih, _ in per_cam_hits.values():
                has_any[ih] = True
            g_ids = np.flatnonzero(has_any)
            if len(g_ids) < 50:
                break
            Ng = len(g_ids)
            inv_g = -np.ones(len(u_g), int)
            inv_g[g_ids] = np.arange(Ng)
            oc_l = [np.full(Ng, hub, int)]
            op_l = [np.arange(Ng)]
            ouv_l = [u_g[g_ids]]
            for oi, (ih, uvh) in per_cam_hits.items():
                if len(ih) > 0:
                    oc_l.append(np.full(len(ih), oi, int))
                    op_l.append(inv_g[ih])
                    ouv_l.append(uvh)
            oc_d = np.concatenate(oc_l)
            op_d = np.concatenate(op_l)
            ouv_d = np.vstack(ouv_l)
            X_d = X_g[g_ids]

            # Cross-pair direct loop closure (e.g. front <-> profile) on passes >= 1:
            # locks wide-baseline relative pose/focal directly instead of 2-hop through hub only!
            if d_pass >= 1 and len(other_locs) >= 2:
                extra_X, extra_oc, extra_op, extra_ouv = [], [], [], []
                base_pid = len(X_d)
                for ai_idx in range(len(other_locs)):
                    for bi_idx in range(ai_idx + 1, len(other_locs)):
                        ca, cb = other_locs[ai_idx], other_locs[bi_idx]
                        ang_ab = float(np.degrees(np.arccos(np.clip(np.dot(Rs[ca][2], Rs[cb][2]), -1.0, 1.0))))
                        if ang_ab > 95.0:
                            continue
                        ih_a, uv_a = per_cam_hits[ca]
                        if len(ih_a) < 30:
                            continue
                        ih_ab, uv_b, _ = _match_points_mc(
                            reg_cts, reg_shapes, reg_masks, X_g[ih_a], nrms_g[ih_a], uv_a,
                            ca, cb, Ks, Rs, ts, rad_c=max(3, rad_d + 1), step_c=1,
                            ncc_thr=0.68, sharp_thr=0.14, half=7, device=dev,
                        )
                        if len(ih_ab) > 0:
                            Pb = X_g[ih_a[ih_ab]] @ Rs[cb].T + ts[cb]
                            prb = (Pb @ Ks[cb].T)[:, :2] / np.maximum(Pb[:, 2:3], 1e-4)
                            okb = np.linalg.norm(prb - uv_b, axis=1) < (pro_lim * 1.5)
                            ih_ab, uv_b = ih_ab[okb], uv_b[okb]
                        if len(ih_ab) >= 15:
                            pids = np.arange(base_pid, base_pid + len(ih_ab))
                            base_pid += len(ih_ab)
                            extra_X.append(X_g[ih_a[ih_ab]])
                            extra_oc.extend([np.full(len(ih_ab), ca, int), np.full(len(ih_ab), cb, int)])
                            extra_op.extend([pids, pids])
                            extra_ouv.extend([uv_a[ih_ab], uv_b])
                if extra_X:
                    X_d = np.vstack([X_d] + extra_X)
                    oc_d = np.concatenate([oc_d] + extra_oc)
                    op_d = np.concatenate([op_d] + extra_op)
                    ouv_d = np.vstack([ouv_d] + extra_ouv)
                    Ng = len(X_d)

            # Stage A: fixed pp (globally converges focal & pose without pp runaway!)
            Ks, Rs, ts, X_d, errs_d, f_sigmas = _schur_ba(
                Ks, Rs, ts, reg_shapes, X_d, oc_d, op_d, ouv_d,
                free_pp=False, huber=(0.8, 0.4, 0.25)[d_pass], iters=70, balance_cams=False,
            )
            keep = errs_d < (0.65, 0.35, 0.25)[d_pass]
            cnt = np.bincount(op_d[keep], minlength=Ng)
            keep &= cnt[op_d] >= 2
            oc_f, op_f, ouv_f = oc_d[keep], op_d[keep], ouv_d[keep]
            up = np.unique(op_f)
            if len(up) < 50:
                break
            rm = -np.ones(Ng, int)
            rm[up] = np.arange(len(up))
            op_m = rm[op_f]
            # Stage B: free pp with loose prior (250px), then tight prune + final polish!
            pp_s = 250.0
            Ks, Rs, ts, X_cur, errs_f, f_sigmas = _schur_ba(
                Ks, Rs, ts, reg_shapes, X_d[up], oc_f, op_m, ouv_f,
                free_pp=True, huber=(0.30, 0.18, 0.14)[d_pass], pp_sigma=pp_s, iters=80, balance_cams=False,
            )
            keep2 = errs_f < (0.40, 0.24, 0.18)[d_pass]
            cnt2 = np.bincount(op_m[keep2], minlength=len(up))
            keep2 &= cnt2[op_m] >= 2
            oc_f2, op_f2, ouv_f2 = oc_f[keep2], op_m[keep2], ouv_f[keep2]
            up2 = np.unique(op_f2)
            if len(up2) >= 50:
                rm2 = -np.ones(len(up), int)
                rm2[up2] = np.arange(len(up2))
                Ks, Rs, ts, X_cur, errs_f, f_sigmas = _schur_ba(
                    Ks, Rs, ts, reg_shapes, X_cur[up2], oc_f2, rm2[op_f2], ouv_f2,
                    free_pp=True, huber=(0.18, 0.14, 0.12)[d_pass], pp_sigma=pp_s, iters=80, balance_cams=False,
                )
                if verbose:
                    cnts = [int((oc_f2 == i).sum()) for i in range(M_reg)]
                    n3 = int((np.bincount(rm2[op_f2]) >= 3).sum())
                    print(f"[cam_solve] dense BA pass {d_pass}: pts={len(up2)}, per_cam={cnts}, >=3v={n3}, med={np.median(errs_f):.3f}px")

    # 4. Register BA rig into template-head world frame (Z up, metres, front -Y)
    reg_names = [names[i] for i in reg_orig]
    reg_imgs = [imgs_bgr[i] for i in reg_orig]
    s_w, R_w, t_w = _register_to_template_world(reg_names, reg_imgs, Ks, Rs, ts, X_cur, prior_dict)

    out: dict[str, dict[str, Any]] = {}
    for loc_i, orig_i in enumerate(reg_orig):
        n = names[orig_i]
        R_out = Rs[loc_i] @ R_w.T
        C_ba = -Rs[loc_i].T @ ts[loc_i]
        C_out = s_w * (R_w @ C_ba) + t_w
        t_out = -R_out @ C_out
        H, W = shapes[orig_i]
        out[n] = dict(
            K=Ks[loc_i].tolist(),
            R=R_out.tolist(),
            t=t_out.tolist(),
            width=int(W),
            height=int(H),
            focal_sigma_px=float(f_sigmas[loc_i]),
        )

    # 5. Solve any remaining non-face view (e.g. 03-05-back-head) cleanly via silhouette alignment
    #    in the frozen template world frame (never modifies or corrupts the locked face cameras!).
    for orig_i in range(M_all):
        n = names[orig_i]
        if n not in out:
            mk_r = (np.asarray(masks[n]) > 0).astype(np.uint8) if (masks and n in masks and masks[n] is not None) else masks_u8[orig_i]
            # W-212: Resolution-relative rear-view focal clamp (never force 3000px focal on 512px/1024px portraits!)
            dim_r = float(max(mk_r.shape[0], mk_r.shape[1]))
            f_lo, f_hi = 0.8 * dim_r, 3.2 * dim_r
            med_f = float(np.median([K[0, 0] for K in Ks])) if Ks else 1.85 * dim_r
            ref_f = float(np.clip(med_f, f_lo, f_hi))
            out[n] = _solve_back_view_silhouette(mk_r, prior_dict, ref_focal=ref_f)
            if verbose:
                print(f"[cam_solve] silhouette-solved rear view {n} (frozen face rig untouched)")
    return out


def refine_with_mesh(
    cameras: dict[str, dict[str, Any]],
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray] | None,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    passes: int = 2,
    stride: int = 8,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Mesh-guided photometric Bundle Adjustment (FT-3):
    Uses the current 3D surface mesh (verts, faces) for exact depth, normals, and occlusion gating across
    the entire visible head (nose tip to ear & neck), computes subpixel homography-warped zero-SSS ZNCC
    tracks across ALL overlapping face camera pairs, and polishes K, R, t via analytical Schur-LM BA.
    """
    from .sfs_fit import id_buffer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    face_names = [n for n in sorted(cameras) if "back" not in n.lower() and n in images]
    if len(face_names) < 2:
        return cameras

    M = len(face_names)
    Ks = [np.array(cameras[n]["K"], np.float64).copy() for n in face_names]
    Rs = [np.array(cameras[n]["R"], np.float64).copy() for n in face_names]
    ts = [np.array(cameras[n]["t"], np.float64).copy() for n in face_names]
    Ks0 = [K.copy() for K in Ks]; Rs0 = [R.copy() for R in Rs]; ts0 = [t.copy() for t in ts]
    shapes = [(images[n].shape[0], images[n].shape[1]) for n in face_names]
    masks_u8 = [
        (np.asarray(masks[n]) > 0).astype(np.uint8) if (masks and n in masks and masks[n] is not None)
        else np.ones(shapes[i], np.uint8)
        for i, n in enumerate(face_names)
    ]
    cts = [_make_chroma_tensor(images[n], dev) for n in face_names]
    grays = [cv2.cvtColor(images[n], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 for n in face_names]

    Vt = torch.tensor(np.asarray(verts, np.float32), device=dev)
    Ft = torch.tensor(np.asarray(faces, np.int64), device=dev)
    fn_all = torch.nn.functional.normalize(
        torch.linalg.cross(Vt[Ft[:, 1]] - Vt[Ft[:, 0]], Vt[Ft[:, 2]] - Vt[Ft[:, 0]]), dim=-1
    )

    # Pick hub view (most central optical axis, typically 45-degree view)
    z_dirs = [R[2] for R in Rs]
    hub = int(np.argmax([sum(abs(float(np.dot(z_dirs[i], z_dirs[j]))) for j in range(M) if j != i) for i in range(M)]))
    others = [i for i in range(M) if i != hub]

    for p_it in range(passes):
        # Compute per-view z-buffers & raycast mesh surface on hub
        dm_list = []
        id_hub, bary_hub = None, None
        for i in range(M):
            H, W = shapes[i]
            Kt = torch.tensor(Ks[i], dtype=torch.float32, device=dev)
            Rt = torch.tensor(Rs[i], dtype=torch.float32, device=dev)
            tt = torch.tensor(ts[i], dtype=torch.float32, device=dev)
            idb, bary = id_buffer(Vt, Ft, Kt, Rt, tt, W, H, smax=40)
            if i == hub:
                id_hub, bary_hub = idb.reshape(H, W).cpu().numpy(), bary.reshape(H, W, 3).cpu().numpy()
            m_ = idb >= 0
            tri_ = idb[m_]
            zc = ((Vt[Ft[tri_]] @ Rt.T + tt)[:, :, 2] * bary[m_]).sum(1)
            dm = torch.full((H * W,), float("inf"), device=dev)
            dm[torch.nonzero(m_)[:, 0]] = zc
            dm_list.append(dm.reshape(H, W).cpu().numpy())

        Hh, Wh = shapes[hub]
        gh = grays[hub]
        mu = cv2.blur(gh, (15, 15))
        sd = np.sqrt(np.maximum(cv2.blur(gh * gh, (15, 15)) - mu * mu, 0.0))
        ys, xs = np.mgrid[40 : Hh - 40 : stride, 40 : Wh - 40 : stride]
        ys, xs = ys.ravel(), xs.ravel()
        ok = (id_hub[ys, xs] >= 0) & (masks_u8[hub][ys, xs] > 0) & (sd[ys, xs] > 0.006)
        ys, xs = ys[ok], xs[ok]
        if len(ys) < 100:
            break
        tri_h = id_hub[ys, xs]
        bw_h = bary_hub[ys, xs]
        V_np = np.asarray(verts, np.float64)
        F_np = np.asarray(faces, np.int64)
        X_g = (V_np[F_np[tri_h]] * bw_h[..., None]).sum(1)
        nrms_g = fn_all[torch.tensor(tri_h, device=dev)].cpu().numpy().astype(np.float64)
        u_g = np.column_stack([xs, ys]).astype(np.float64)

        rad_d = 6 if p_it == 0 else 3
        pro_lim = 4.0 if p_it == 0 else 1.8
        per_cam_hits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for oi in others:
            # Visibility & z-buffer occlusion gate in other view
            Po = X_g @ Rs[oi].T + ts[oi]
            pro = (Po @ Ks[oi].T)[:, :2] / np.maximum(Po[:, 2:3], 1e-4)
            Ho, Wo = shapes[oi]
            xi = np.clip(np.round(pro[:, 0]).astype(int), 0, Wo - 1)
            yi = np.clip(np.round(pro[:, 1]).astype(int), 0, Ho - 1)
            vis_o = (Po[:, 2] > 0.05) & (Po[:, 2] <= dm_list[oi][yi, xi] + 0.004)
            vidx = np.flatnonzero(vis_o)
            if len(vidx) < 30:
                per_cam_hits[oi] = (np.zeros(0, int), np.zeros((0, 2), np.float64))
                continue
            ang = float(np.degrees(np.arccos(np.clip(np.dot(Rs[hub][2], Rs[oi][2]), -1.0, 1.0))))
            ih_sub, uvh, _ = _match_points_mc(
                cts, shapes, masks_u8, X_g[vidx], nrms_g[vidx], u_g[vidx],
                hub, oi, Ks, Rs, ts, rad_c=rad_d, step_c=1,
                ncc_thr=(0.74 if ang < 50.0 else 0.64), sharp_thr=(0.15 if ang < 50.0 else 0.12),
                half=7, device=dev,
            )
            ih = vidx[ih_sub]
            if len(ih) > 0:
                ok_p = np.linalg.norm(pro[ih] - uvh, axis=1) < pro_lim
                ih, uvh = ih[ok_p], uvh[ok_p]
            per_cam_hits[oi] = (ih, uvh)

        has_any = np.zeros(len(u_g), bool)
        for ih, _ in per_cam_hits.values():
            has_any[ih] = True
        g_ids = np.flatnonzero(has_any)
        if len(g_ids) < 80:
            break
        Ng = len(g_ids)
        inv_g = -np.ones(len(u_g), int)
        inv_g[g_ids] = np.arange(Ng)
        oc_l = [np.full(Ng, hub, int)]
        op_l = [np.arange(Ng)]
        ouv_l = [u_g[g_ids]]
        for oi, (ih, uvh) in per_cam_hits.items():
            if len(ih) > 0:
                oc_l.append(np.full(len(ih), oi, int))
                op_l.append(inv_g[ih])
                ouv_l.append(uvh)
        oc_d = np.concatenate(oc_l); op_d = np.concatenate(op_l); ouv_d = np.vstack(ouv_l)
        X_d = X_g[g_ids]

        Ks, Rs, ts, X_d, errs_d, f_sigmas = _schur_ba(
            Ks, Rs, ts, shapes, X_d, oc_d, op_d, ouv_d,
            free_pp=True, huber=(0.25 if p_it == 0 else 0.14), pp_sigma=250.0, iters=80, balance_cams=False,
        )
        keep = errs_d < (0.35 if p_it == 0 else 0.20)
        cnt = np.bincount(op_d[keep], minlength=Ng)
        keep &= cnt[op_d] >= 2
        oc_f, op_f, ouv_f = oc_d[keep], op_d[keep], ouv_d[keep]
        up = np.unique(op_f)
        if len(up) >= 80:
            rm = -np.ones(Ng, int); rm[up] = np.arange(len(up))
            Ks, Rs, ts, X_d, errs_f, f_sigmas = _schur_ba(
                Ks, Rs, ts, shapes, X_d[up], oc_f, rm[op_f], ouv_f,
                free_pp=True, huber=(0.16 if p_it == 0 else 0.10), pp_sigma=250.0, iters=80, balance_cams=False,
            )
            if verbose:
                cnts = [int((oc_f == i).sum()) for i in range(M)]
                n3 = int((np.bincount(rm[op_f]) >= 3).sum())
                print(f"[refine_with_mesh] pass {p_it}: pts={len(up)}, per_cam={cnts}, >=3v={n3}, med={np.median(errs_f):.3f}px, f={[round(K[0,0],1) for K in Ks]}")

    # Re-align refined rig back to input rig's Sim(3) world frame (preserving mesh world coords & scale!)
    C0 = np.array([-R.T @ t for R, t in zip(Rs0, ts0)])
    C1 = np.array([-R.T @ t for R, t in zip(Rs, ts)])
    Rm_a = sum(R0.T @ R1 for R0, R1 in zip(Rs0, Rs))
    U_, _, Vt_ = np.linalg.svd(Rm_a)
    Rw = U_ @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U_ @ Vt_))]) @ Vt_
    c0m, c1m = C0.mean(0), C1.mean(0)
    sc = float(np.linalg.norm(C0 - c0m, axis=1).sum() / max(np.linalg.norm(C1 - c1m, axis=1).sum(), 1e-9))
    tw = c0m - sc * (Rw @ c1m)

    out = {k: dict(v) for k, v in cameras.items()}
    for i, n in enumerate(face_names):
        R_out = Rs[i] @ Rw.T
        C_out = sc * (Rw @ C1[i]) + tw
        t_out = -R_out @ C_out
        out[n] = dict(
            K=Ks[i].tolist(),
            R=R_out.tolist(),
            t=t_out.tolist(),
            width=int(shapes[i][1]),
            height=int(shapes[i][0]),
        )
    return out
