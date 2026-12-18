"""Diagnostic: how accurate are triangulated cross-view feature matches (TRUE cameras)? Reports distance of triangulated points to the GT surface."""
import sys, json, numpy as np, cv2, torch, pathlib
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval"))
import metrics as M
def run(s, a="03-01-front-head", b="03-02-45-degree-head", feat="sift", ep_px=1.0):
    d = root/f"eval/synthetic_gt/gt_{s}"; cj = json.load(open(d/"cameras_gt.json")); gt = np.load(d/"gt_head.npz")
    ims = [cv2.imread(str(d/"refs"/f"{n}.png")) for n in (a, b)]; al = [cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127 for n in (a, b)]
    g = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in ims]
    det = cv2.SIFT_create(nfeatures=40000, contrastThreshold=0.01) if feat == "sift" else cv2.AKAZE_create(threshold=1e-4)
    k = []; de = []
    for gi, ai in zip(g, al):
        m = cv2.erode(ai.astype(np.uint8), np.ones((9, 9), np.uint8)); kp, ds = det.detectAndCompute(gi, m); k.append(kp); de.append(ds)
    if de[0] is None or de[1] is None: return None
    norm = cv2.NORM_L2 if feat == "sift" else cv2.NORM_HAMMING
    mt = cv2.BFMatcher(norm).knnMatch(de[0], de[1], k=2); good = [m for m, n in (x for x in mt if len(x) == 2) if m.distance < 0.85 * n.distance]
    p0 = np.float32([k[0][m.queryIdx].pt for m in good]); p1 = np.float32([k[1][m.trainIdx].pt for m in good])
    K0, R0, t0 = [np.array(cj[a][x]) for x in ("K", "R", "t")]; K1, R1, t1 = [np.array(cj[b][x]) for x in ("K", "R", "t")]
    Rr = R1 @ R0.T; tr = t1 - Rr @ t0; tx = np.array([[0, -tr[2], tr[1]], [tr[2], 0, -tr[0]], [-tr[1], tr[0], 0]]); F = np.linalg.inv(K1).T @ tx @ Rr @ np.linalg.inv(K0)
    x0 = np.c_[p0, np.ones(len(p0))]; x1 = np.c_[p1, np.ones(len(p1))]; l = x0 @ F.T; ed = np.abs((l * x1).sum(1)) / np.linalg.norm(l[:, :2], axis=1)
    ok = ed < ep_px; p0, p1 = p0[ok], p1[ok]
    X = cv2.triangulatePoints(K0 @ np.c_[R0, t0], K1 @ np.c_[R1, t1], p0.T, p1.T); X = (X[:3] / X[3]).T
    sel = X[:, 1] < np.median(gt["verts"][gt["verts"][:, 2] > 1.5][:, 1])   # front-of-face points only
    dd = M.point_triangle_dist(X[sel], gt["verts"], gt["faces"], k=32) * 1000 if sel.any() else np.array([np.nan])
    return dict(matches=len(good), epipolar_ok=int(ok.sum()), front_pts=int(sel.sum()), median_mm=float(np.median(dd)), mean_mm=float(np.mean(dd)), p90_mm=float(np.percentile(dd, 90)), frac_below_0p5mm=float((dd < 0.5).mean()))
if __name__ == "__main__":
    for s in (2001, 2002):
        for feat in ("sift",): print(s, feat, run(s, feat=feat))
