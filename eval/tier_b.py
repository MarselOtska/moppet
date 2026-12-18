"""Tier B: true-3D face surface distance to synthetic ground truth, after rigid (no scale) ICP alignment."""
import sys, pathlib, numpy as np, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import metrics as M

def face_rule(gt_verts):
    """Fixed face-region rule derived once from the GT mesh (applied identically to every point set)."""
    hd = gt_verts[gt_verts[:, 2] > 1.50]
    return float(0.5 * (hd[:, 1].min() + hd[:, 1].max())) - 0.01      # mid-depth plane of the head

def face_mask(V, ycut):
    return (V[:, 2] > 1.50) & (V[:, 2] < 1.72) & (V[:, 1] < ycut)

def visible_mask_points(gt_verts, gt_faces, S, cams, n=10_000_000, W=2048, H=2048, cos_min=0.1, eps=0.0008, device="cuda"):
    """Which of the points S (on the GT surface) are seen by >=1 input camera. Dense point z-buffer (evaluation only)."""
    import torch
    gt = trimesh.Trimesh(gt_verts, gt_faces, process=False)
    P, fi = trimesh.sample.sample_surface(gt, n, seed=11); keep = P[:, 2] > 1.38; P, fi = P[keep], fi[keep]
    Pt = torch.tensor(P, dtype=torch.float32, device=device); Q = torch.tensor(S, dtype=torch.float32, device=device)
    Nq = torch.tensor(gt.face_normals[trimesh.proximity.nearby_faces(gt, S)[0]] if False else 0.0)
    vis = torch.zeros(len(Q), dtype=torch.bool, device=device)
    for c in cams.values():
        K, R, t = (torch.tensor(np.array(c[k]), dtype=torch.float32, device=device) for k in ("K", "R", "t"))
        def proj(X): pc = X @ R.T + t; return (pc @ K.T)[:, :2] / pc[:, 2:3], pc[:, 2]
        uv, z = proj(Pt); x = uv[:, 0].long().clamp(0, W - 1); y = uv[:, 1].long().clamp(0, H - 1)
        buf = torch.full((H * W,), float("inf"), device=device); buf.scatter_reduce_(0, y * W + x, z, reduce="amin")
        buf = -torch.nn.functional.max_pool2d(-buf.view(1, 1, H, W), 3, 1, 1).view(-1)
        uq, zq = proj(Q); xq = uq[:, 0].long().clamp(0, W - 1); yq = uq[:, 1].long().clamp(0, H - 1)
        vis |= (zq <= buf[yq * W + xq] + eps) & (uq[:, 0] > 0) & (uq[:, 0] < W) & (uq[:, 1] > 0) & (uq[:, 1] < H)
    return vis.cpu().numpy()


def rigid_register(pred_verts, pred_faces, gt_verts, gt_faces, icp_iters=8, seed=1):
    """Rigid (no scale) trimmed ICP of the predicted face onto the GT face. Returns R, t such that pred @ R.T + t is aligned."""
    yc = face_rule(gt_verts); gt = trimesh.Trimesh(gt_verts, gt_faces, process=False)
    S, _ = trimesh.sample.sample_surface(gt, 300000, seed=0); S = S[face_mask(S, yc)]
    Pa, _ = trimesh.sample.sample_surface(trimesh.Trimesh(pred_verts, pred_faces, process=False), 300000, seed=seed)
    P = Pa[face_mask(Pa, yc)]
    if len(P) < 1000:   # template in another frame: seed with a centroid match using the upper-head vertices
        hd = pred_verts[pred_verts[:, 2] > np.percentile(pred_verts[:, 2], 85)]; P = Pa[Pa[:, 2] > np.percentile(Pa[:, 2], 85)]
    tree = cKDTree(S); R_tot, t_tot = np.eye(3), np.zeros(3)
    for _ in range(icp_iters):
        d0, idx = tree.query(P); keep = d0 <= np.percentile(d0, 90)
        R, t = M.rigid_align(P[keep], S[idx[keep]]); P = P @ R.T + t; R_tot, t_tot = R @ R_tot, R @ t_tot + t
    return R_tot, t_tot


def tier_b_sim(pred_verts, pred_faces, gt_verts, gt_faces, **kw):
    """SECONDARY metric for image-only runs whose cameras have an unknowable metric scale (see report.md): the prediction is uniformly rescaled
    (Umeyama scale from trimmed face correspondences) before the normal rigid Tier B. The official Tier B number stays the rigid, no-scale one."""
    yc = face_rule(gt_verts); gt = trimesh.Trimesh(gt_verts, gt_faces, process=False); pm = trimesh.Trimesh(pred_verts, pred_faces, process=False)
    Pa, _ = trimesh.sample.sample_surface(pm, 200000, seed=1)
    S_all, _ = trimesh.sample.sample_surface(gt, 200000, seed=0); S = S_all[face_mask(S_all, yc)]; tree = cKDTree(S); sc = 1.0
    P = Pa[tree.query(Pa)[0] < 0.12].astype(np.float64); pc0 = P.mean(0)      # pred samples near the GT face (the pred may start cm away: no face-rule on the pred side for the coarse stage)
    for it in range(14):          # 8 rigid iterations to converge from a cm-level start, then 6 with the Umeyama scale
        d0, idx = tree.query(P); keep = d0 <= np.percentile(d0, 60 if it < 8 else 50); A, Bm = P[keep], S[idx[keep]]
        R, t = M.rigid_align(A, Bm); P = P @ R.T + t
        if it >= 8:
            a = A - A.mean(0); b = Bm - Bm.mean(0); k = float((a * b).sum() / max((a * a).sum(), 1e-12)); k = min(max(k, 0.9), 1.1)
            cp = P.mean(0); P = (P - cp) * k + cp; sc *= k
    out = tier_b((np.asarray(pred_verts) - pc0) * sc + pc0, pred_faces, gt_verts, gt_faces, **kw); out["scale_applied"] = float(sc); return out


def tier_b(pred_verts, pred_faces, gt_verts, gt_faces, icp_iters=3, cams=None, gt_vis=None):
    gt = trimesh.Trimesh(gt_verts, gt_faces, process=False)
    yc = face_rule(gt_verts)
    pm = trimesh.Trimesh(pred_verts, pred_faces, process=False)
    Pa, _ = trimesh.sample.sample_surface(pm, 400000, seed=1)
    P = Pa[face_mask(Pa, yc)].astype(np.float64)
    S_all, _ = trimesh.sample.sample_surface(gt, 400000, seed=0)
    S_face = S_all[face_mask(S_all, yc)]
    tree = cKDTree(S_face)
    R_tot, t_tot = np.eye(3), np.zeros(3)
    for _ in range(icp_iters):                      # rigid ICP, no scale, trimmed to best 90%
        d0, idx = tree.query(P); keep = d0 <= np.percentile(d0, 90)
        R, t = M.rigid_align(P[keep], S_face[idx[keep]]); P = P @ R.T + t; R_tot, t_tot = R @ R_tot, R @ t_tot + t
    # exact point-to-triangle distances (no sampling floor): aligned pred samples -> GT mesh, GT face samples -> aligned pred mesh
    d_pg = M.point_triangle_dist(P, np.asarray(gt_verts, np.float64), np.asarray(gt_faces))
    R_, t_ = R_tot, t_tot
    pm2 = trimesh.Trimesh(pred_verts @ R_.T + t_, pred_faces, process=False)
    d_gp = M.point_triangle_dist(S_face, np.asarray(pm2.vertices), np.asarray(pred_faces))
    d = np.concatenate([d_pg, d_gp]) * 1000.0       # symmetric, mm
    d_gp_mm = d_gp * 1000.0
    out = dict(
        mean_mm=float(d.mean()),
        p95_mm=float(np.percentile(d, 95)),
        f_05mm=float((d_gp_mm <= 0.5).mean()),
        f_15mm=float((d_gp_mm <= 1.5).mean()),
        n=int(len(d)),
    )
    if cams is not None:        # visible-surface variant: GT face samples seen by >=1 input camera (+ their nearest-pred counterparts)
        vis = visible_mask_points(gt_verts, gt_faces, S_face, cams)
        dv = np.concatenate([d_pg[M.point_triangle_dist.__defaults__ and slice(0, 0)] if False else d_gp[vis]]) * 1000.0
        # visible-surface metric: GT-visible samples -> pred (exact), PLUS the full pred->GT direction over the whole face region
        # (so garbage anywhere in the predicted face is still penalised; the metric cannot be gamed by fitting only visible patches)
        dv = np.concatenate([d_gp[vis], d_pg]) * 1000.0
        out.update(mean_vis_mm=float(dv.mean()), p95_vis_mm=float(np.percentile(dv, 95)), vis_frac=float(vis.mean()))
    if cams is not None and gt_vis is not None:   # OBSERVABLE-surface variant: GT surface seen by >=1 of the used cameras with ALL meshes (eyes, teeth, tongue, hair) occluding
        vm, names = gt_vis["vis"], [str(x) for x in gt_vis["cam_names"]]; cols = [names.index(k) for k in cams if k in names]
        vv = vm[:, cols].any(1); vt = cKDTree(np.asarray(gt_verts))
        vis_s = vv[vt.query(S_face)[1]]; vis_p = vv[vt.query(S_face[tree.query(P)[1]])[1]]
        do = np.concatenate([d_gp[vis_s], d_pg[vis_p]]) * 1000.0
        out.update(
            mean_obs_mm=float(do.mean()),
            p95_obs_mm=float(np.percentile(do, 95)),
            f_05mm_obs=float((d_gp_mm[vis_s] <= 0.5).mean()) if vis_s.any() else 0.0,
            f_15mm_obs=float((d_gp_mm[vis_s] <= 1.5).mean()) if vis_s.any() else 0.0,
            obs_frac=float(vis_s.mean()),
        )
    return out

if __name__ == "__main__":
    gt = np.load(sys.argv[1]); pr = np.load(sys.argv[2])
    print(tier_b(pr["verts"], pr["faces"], gt["verts"], gt["faces"]))
