"""Independent evaluation metrics (no imports from the fitting code)."""
import numpy as np, cv2
from scipy import ndimage as ndi

def normalize_long_edge(img, long_edge=2048, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]; s = long_edge / max(h, w)
    return cv2.resize(img, (round(w*s), round(h*s)), interpolation=interp), s

def project(verts, K, R, t):
    pc = verts @ R.T + t
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]

def silhouette(verts, faces, K, R, t, h, w, ss=2):
    """Filled-triangle silhouette, rendered at ss x supersampling then thresholded (>=0.5)."""
    uv, z = project(verts.astype(np.float64), K, R, t)
    tri = (uv[faces] * ss).astype(np.float64)
    ok = (z[faces] > 1e-3).all(1)
    img = np.zeros((h*ss, w*ss), np.uint8)
    for p in np.round(tri[ok] * 16).astype(np.int32):   # shift=4 sub-pixel
        cv2.fillConvexPoly(img, p, 255, lineType=cv2.LINE_8, shift=4)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) >= 128

def iou(a, b):
    a = a.astype(bool); b = b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0

def contour(mask):
    m = mask.astype(np.uint8)
    er = cv2.erode(m, np.ones((3, 3), np.uint8))
    return (m - er).astype(bool)

def chamfer_px(mask_a, mask_b):
    """Symmetric mean contour distance in px."""
    ca, cb = contour(mask_a), contour(mask_b)
    if not ca.any() or not cb.any(): return float("inf")
    da = ndi.distance_transform_edt(~ca); db = ndi.distance_transform_edt(~cb)
    return float(0.5 * (db[ca].mean() + da[cb].mean()))

def landmark_err_px(pred, ref):
    return float(np.linalg.norm(pred - ref, axis=1).mean())

def surface_distance_mm(pred_pts, gt_verts, gt_faces, n=200000, seed=0):
    """Point-to-surface distance (mm) from pred_pts to dense samples of the GT mesh. Units metres in -> mm out."""
    import trimesh
    from scipy.spatial import cKDTree
    gt = trimesh.Trimesh(gt_verts, gt_faces, process=False)
    s, _ = trimesh.sample.sample_surface(gt, n, seed=seed)
    d, _ = cKDTree(s).query(pred_pts)
    return d * 1000.0

def rigid_align(src, dst):
    """Kabsch rigid (no scale) of src onto dst, corresponding points."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src-cs).T @ (dst-cd); U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cd - R @ cs

def point_triangle_dist(points, verts, faces, k=32, device=None):
    """Exact distance from each point to the triangle mesh. Candidate triangles = k nearest centroids (KD-tree),
    then Ericson's closest-point-on-triangle, vectorised in torch (float64). Metres in, metres out."""
    import torch
    from scipy.spatial import cKDTree
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tri = verts[faces]; cen = tri.mean(1)
    _, cand = cKDTree(cen).query(points, k=k)
    P = torch.as_tensor(points, dtype=torch.float64, device=dev)[:, None, :]
    T = torch.as_tensor(tri, dtype=torch.float64, device=dev)[torch.as_tensor(cand, device=dev)]   # (N,k,3,3)
    A, B, C = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab*ap).sum(-1), (ac*ap).sum(-1)
    bp = P - B; d3, d4 = (ab*bp).sum(-1), (ac*bp).sum(-1)
    cp = P - C; d5, d6 = (ab*cp).sum(-1), (ac*cp).sum(-1)
    vc = d1*d4 - d3*d2; vb = d5*d2 - d1*d6; va = d3*d6 - d5*d4
    eps = 1e-30
    # region tests, evaluated as a chain of torch.where from the general (face) case outward
    denom = (va + vb + vc).clamp(min=eps)
    v, w = vb / denom, vc / denom
    Q = A + ab * v[..., None] + ac * w[..., None]                       # inside face
    def edge(Pa, Pb, num, den):                                          # clamp-t along segment
        t = (num / den.clamp(min=eps)).clamp(0, 1); return Pa + (Pb - Pa) * t[..., None]
    Q = torch.where(((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))[..., None], edge(B, C, d4 - d3, (d4 - d3) + (d5 - d6)), Q)
    Q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], edge(A, C, d2, d2 - d6), Q)
    Q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], edge(A, B, d1, d1 - d3), Q)
    Q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], C.expand_as(Q), Q)
    Q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], B.expand_as(Q), Q)
    Q = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], A.expand_as(Q), Q)
    return torch.linalg.norm(Q - P, dim=-1).min(1).values.cpu().numpy()
