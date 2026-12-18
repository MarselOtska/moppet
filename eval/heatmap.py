"""Error heatmap: signed-magnitude surface distance of the (rigidly aligned) prediction, painted on GT face samples, front + side views."""
import sys, pathlib, numpy as np, cv2, trimesh
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import metrics as M, tier_b as B
from scipy.spatial import cKDTree

def heatmap(pred_v, pred_f, gt_v, gt_f, out_png, vmax_mm=6.0, gt_vis=None):
    yc = B.face_rule(gt_v); gt = trimesh.Trimesh(gt_v, gt_f, process=False)
    S, fi = trimesh.sample.sample_surface(gt, 300000, seed=0); keep = B.face_mask(S, yc); S = S[keep]
    pm = trimesh.Trimesh(pred_v, pred_f, process=False); Pa, _ = trimesh.sample.sample_surface(pm, 300000, seed=1); P = Pa[B.face_mask(Pa, yc)]
    from scipy.spatial import cKDTree
    tree = cKDTree(S)
    R_tot, t_tot = np.eye(3), np.zeros(3)
    for _ in range(3):
        d0, idx = tree.query(P); keep = d0 <= np.percentile(d0, 90)
        R, t = M.rigid_align(P[keep], S[idx[keep]]); P = P @ R.T + t; R_tot, t_tot = R @ R_tot, R @ t_tot + t
    pm2 = trimesh.Trimesh(pred_v @ R_tot.T + t_tot, pred_f, process=False)
    d = M.point_triangle_dist(S, np.asarray(pm2.vertices), np.asarray(pred_f)) * 1000
    if gt_vis is not None:   # observable surface only (all cameras, all meshes occluding): paint just those samples
        vv = gt_vis["vis"].any(1); ov = vv[cKDTree(np.asarray(gt_v)).query(S)[1]]; S = S[ov]; d = d[ov]
    # signed by pred being behind (negative) or in front of GT along the GT normal is omitted; magnitude only
    def paint(u, v, size=520):
        img = np.zeros((size, size, 3), np.uint8); lo = np.array([u.min(), v.min()]); hi = np.array([u.max(), v.max()]); sc = (size - 20) / (hi - lo).max()
        x = ((u - lo[0]) * sc + 10).astype(int); y = (size - 10 - (v - lo[1]) * sc).astype(int)
        col = cv2.applyColorMap(np.clip(d / vmax_mm * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
        order = np.argsort(-S[:, 1]) if u is S[:, 0] else np.arange(len(S))
        img[y, x] = col; img = cv2.dilate(img, np.ones((3, 3), np.uint8)); return img
    front = paint(S[:, 0], S[:, 2]); side = paint(S[:, 1], S[:, 2])
    bar = np.tile(cv2.applyColorMap(np.linspace(0, 255, 520).astype(np.uint8)[None, :], cv2.COLORMAP_JET), (24, 1, 1))
    img = np.vstack([np.hstack([front, side]), np.hstack([bar, np.zeros_like(bar)])[:, :1040]])
    cv2.putText(img, f"0 mm", (4, 540), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1); cv2.putText(img, f"{vmax_mm:.0f} mm", (470, 540), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    cv2.putText(img, f"mean {d.mean():.2f} p95 {np.percentile(d,95):.2f} mm", (540, 540), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    cv2.imwrite(str(out_png), img); return d

if __name__ == "__main__":
    prefix, s = sys.argv[1], int(sys.argv[2]); root = pathlib.Path(__file__).resolve().parents[1]
    gt = np.load(root/f"eval/synthetic_gt/gt_{s}/gt_head.npz"); pr = np.load(root/f"out/{prefix}{s}/02_face/face_fitted.npz")
    vf = root/f"eval/synthetic_gt/gt_{s}/gt_vis.npz"; gv = dict(np.load(vf)) if (vf.exists() and "--obs" in sys.argv) else None
    d = heatmap(pr["verts"], pr["faces"], gt["verts"], gt["faces"], root/f"out/heatmap_{'obs_' if gv else ''}{prefix}{s}.png", gt_vis=gv); print(d.mean(), np.percentile(d, 95))
