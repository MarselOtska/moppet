"""Coverage diagnostic: observable GT samples -> error vs distance to the nearest confident sweep point from the FITTED mesh."""
import sys, json, numpy as np, cv2, torch, pathlib, trimesh
from scipy.spatial import cKDTree
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval")); sys.path.insert(0, str(root/"src"))
import metrics as M, tier_b as B
from moppet.fit3d import sweep_fit
def main(prefix, s=2001):
    d = root/f"eval/synthetic_gt/gt_{s}"; cj = json.load(open(d/"cameras_gt.json")); gt = np.load(d/"gt_head.npz"); gv = np.load(d/"gt_vis.npz"); pr = np.load(root/f"out/{prefix}{s}/02_face/face_fitted.npz")
    views = {}
    for n, c in cj.items():
        im = cv2.imread(str(d/"refs"/f"{n}.png")); al = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127
        views[n] = sweep_fit.make_view(im, al, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]))
    base = np.load(root/f"out/A_gt_{s}/01_base/base_hd_head.npz"); hw = base["head_weight"]; act = np.flatnonzero(hw > .5); amap = -np.ones(len(hw), int); amap[act] = np.arange(len(act)); Fs = amap[pr["faces"]]; Fs = Fs[(Fs >= 0).all(1)]
    X = torch.tensor(pr["verts"][act].astype(np.float32), device="cuda"); Ft = torch.tensor(Fs, dtype=torch.long, device="cuda"); pts = []
    for rn in ("03-01-front-head", "03-02-45-degree-head", "03-03-profile-head"):
        r = sweep_fit.sweep(X, Ft, views[rn], [v for n, v in views.items() if n != rn], stride=4, span=0.003, step=0.0004)
        m = (r["ok"] & (r["peak"] > 0.7) & (r["sharp"] > 0.06)).cpu().numpy(); pts.append(r["P"].cpu().numpy()[m])
    P = np.concatenate(pts); tree = cKDTree(P)
    yc = B.face_rule(gt["verts"]); S, _ = trimesh.sample.sample_surface(trimesh.Trimesh(gt["verts"], gt["faces"], process=False), 300000, seed=0); S = S[B.face_mask(S, yc)]
    vv = gv["vis"].any(1); S = S[vv[cKDTree(gt["verts"]).query(S)[1]]]
    d_err = M.point_triangle_dist(S, pr["verts"], pr["faces"]) * 1000; dist = tree.query(S)[0] * 1000
    def paint(u, v, col, size=520):
        img = np.zeros((size, size, 3), np.uint8); lo = np.array([u.min(), v.min()]); hi = np.array([u.max(), v.max()]); sc = (size - 20) / (hi - lo).max()
        x = ((u - lo[0]) * sc + 10).astype(int); y = (size - 10 - (v - lo[1]) * sc).astype(int); img[y, x] = col; return cv2.dilate(img, np.ones((5, 5), np.uint8))
    col = cv2.applyColorMap(np.clip(dist / 12 * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
    cv2.imwrite(str(root/f"out/cover_{prefix}{s}.png"), np.hstack([paint(S[:, 0], S[:, 2], col), paint(S[:, 1], S[:, 2], col)]))
    print("observable samples", len(S), "confident points", len(P))
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)):
        m = (dist >= lo) & (dist < hi); print(f"  nearest constraint {lo}-{hi} mm: {m.mean()*100:.1f}% of samples, mean error {d_err[m].mean() if m.any() else float('nan'):.2f} mm, p90 {np.percentile(d_err[m],90) if m.any() else float('nan'):.2f}")
if __name__ == "__main__": main(sys.argv[1])
