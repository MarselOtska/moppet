"""Fit hair-card geometry to the reference silhouettes of the head views.
The hair cards are placed from priors (archetype + Gabor flow + Pixal3D volume); their outer outline rarely matches the photographed hair outline (length,
volume, back-of-head bulk). This optimises a smooth displacement field over the hair vertices (scalp-near vertices pinned by a distance gate) so the
character's silhouette (bare head + hair + body) matches the reference head_silhouette contour in every head view. Cameras: landmark-solved ones are kept;
the others (profile / back / 3-4 back) are solved from the silhouette itself with the current head+hair. Accepted only if mean IoU improves."""
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
from . import body_fit as BF, body_cam as BC

HEAD_KINDS = ("front", "three_quarter_right", "three_quarter_left", "profile_right", "profile_left", "back", "three_quarter_back_right", "three_quarter_back_left")


def _iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0


def refine_hair(hair_verts, hair_faces, base_verts, base_faces, head_w, audit_views, cameras, is_root=None, log=print, iters=3, lam=0.85, max_disp=0.028):
    hv = hair_verts.astype(np.float64)
    # Slice base mesh strictly to head+neck subgraph (drops ~40k torso/leg verts for 6-8x faster silhouette raster!)
    hw_arr = np.asarray(head_w, dtype=np.float32)
    keep_b = hw_arr > 0.04
    if np.sum(keep_b) >= 500:
        bf_arr = np.asarray(base_faces, dtype=np.int64)
        fb_keep = keep_b[bf_arr].all(axis=1)
        used_b = np.unique(bf_arr[fb_keep])
        remap_b = np.full(len(base_verts), -1, dtype=np.int64)
        remap_b[used_b] = np.arange(len(used_b), dtype=np.int64)
        b_v_sub = np.asarray(base_verts, dtype=np.float64)[used_b]
        b_f_sub = remap_b[bf_arr[fb_keep]]
    else:
        b_v_sub = np.asarray(base_verts, dtype=np.float64)
        b_f_sub = np.asarray(base_faces, dtype=np.int64)
    head = base_verts[hw_arr > 0.3]
    V = np.concatenate([b_v_sub, hv]); F = np.concatenate([b_f_sub, np.asarray(hair_faces, dtype=np.int64) + len(b_v_sub)]); idx = np.arange(len(b_v_sub), len(V))
    zchin = float(head[:, 2].min()) if len(head) else 1.5
    head_top = head[head[:, 2] > np.percentile(head[:, 2], 40)] if len(head) else head
    skull_c = head_top.mean(axis=0) if len(head_top) else np.array([0.0, 0.0, zchin + 0.10])
    scalp = cKDTree(head_top)
    head_tree = cKDTree(head) if len(head) else scalp
    dh = scalp.query(hv)[0]; gate = np.clip((dh - 0.005) / 0.025, 0, 1)
    if is_root is not None: gate = gate * (~np.asarray(is_root, bool))
    nrm = trimesh.Trimesh(hair_verts, hair_faces, process=False).vertex_normals
    views = []
    for v in audit_views:
        if v["kind"] not in HEAD_KINDS: continue
        mp = __import__("pathlib").Path(v["masks_dir"]) / "head_silhouette.png"
        if not mp.exists(): continue
        ref = cv2.imread(str(mp), 0) > 127; ys = np.nonzero(ref)[0]
        if len(ys) < 500: continue
        if "copy" in v["name"].lower(): continue
        low_vn = v["name"].lower()
        if low_vn.startswith(("02-", "04-", "05-", "06-")) or any(
            t in low_vn for t in ("jaw dropped", "mouth open", "lips ", "teeth", "smil", "laugh", "surpris", "annoy", "concern", "skept", "sketp", "eyes-closed")
        ):
            continue
        c = cameras.get(v["name"])
        if c is not None:
            cc = -np.array(c["R"]).T @ np.array(c["t"])
            if np.linalg.norm(cc - np.array([0, 0, zchin + 0.1])) > 1.5: continue      # body-scale views: camera is only a silhouette-orbit guess and the hair outline is a few pixels
        elif "body" in v["name"].lower() or v["name"].lower().startswith("02-"):
            continue
        if c is not None and c.get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera", "silhouette_orbit+landmarks"):
            cam = dict(K=c["K"], R=c["R"], t=c["t"])
        elif len(cameras) >= 4:
            # Skip slow Nelder-Mead silhouette camera solves when >=4 calibrated head cameras already span the head.
            continue
        else:
            try: cam = BC.solve_body_camera(V, F, ref, v["kind"], log=lambda *a: None, max_tri=2500, is_head=True)
            except Exception: continue
        # W-415: Filter silhouette contour targets to dilated hair.png so hair cards never pull onto bare face/shoulders!
        hp = __import__("pathlib").Path(v["masks_dir"]) / "hair.png"
        hair_keep = None
        if hp.exists():
            hm_u8 = cv2.imread(str(hp), 0)
            if hm_u8 is not None and hm_u8.shape == ref.shape and int((hm_u8 > 127).sum()) > 150:
                hair_keep = cv2.dilate((hm_u8 > 127).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        views.append(dict(K=np.array(cam["K"]), R=np.array(cam["R"]), t=np.array(cam["t"]), ref=ref, ref_keep_mask=hair_keep, name=v["name"]))
    if len(views) < 2: log("hair silhouette fit: fewer than 2 usable head views, skipped"); return hair_verts
    Vall = V.copy()
    def render(X, Ks, R, t, h, w):
        Vt = Vall.copy(); Vt[idx] = X; return BC._sil(Vt, F, Ks, R, t, h, w)
    for v in views: v["render"] = render
    def ref_ymax(vw, Ks, R, t, s):
        pc = np.array([[0, 0, zchin - 0.06]]) @ R.T + t; uv = pc @ Ks.T; return float(uv[0, 1] / uv[0, 2])
    cen = BF.make_centres(hv, spacing=(0.11, 0.070), near=0.060)
    Wc, X = BF.fit_body(hv, F, nrm, views, cen, None, iters=iters, lam=lam, max_disp=max_disp, gate_vals=gate, max_match_px=90, ref_ymax=ref_ymax, side_max=1.01, log=lambda *a: None)

    # Smooth displacement along each hair ribbon graph (eliminates 90-degree accordion zigzags!)
    import scipy.sparse as sp
    nh = len(hv)
    hf = np.asarray(hair_faces, dtype=np.int64)
    e01, e12, e20 = hf[:, [0, 1]], hf[:, [1, 2]], hf[:, [2, 0]]
    edges_h = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(edges_h)), (edges_h[:, 0], edges_h[:, 1])), shape=(nh, nh)).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
    L_h = (sp.eye(nh, format="csr") - sp.diags(1.0 / deg) @ Adj).tocsr()
    disp = X - hv
    for _ in range(16):
        disp = disp - 0.48 * (L_h @ disp)
    if is_root is not None:
        disp[np.asarray(is_root, bool)] = 0.0
    new = hv + disp

    # Hard skull clearance guard: NEVER allow silhouette warping to bury crown/temple hair inside skull or cap!
    if len(head) > 0:
        d_new, nn_new = head_tree.query(new, k=1)
        r_new = np.linalg.norm(new - skull_c[None, :], axis=1)
        r_orig = np.linalg.norm(hv - skull_c[None, :], axis=1)
        r_head = np.linalg.norm(head[nn_new] - skull_c[None, :], axis=1)
        min_r = np.maximum(r_head + 0.0045, r_orig - 0.0025)
        if is_root is not None:
            min_r = np.where(np.asarray(is_root, bool), r_orig, min_r)
        need_push = r_new < min_r
        if np.any(need_push):
            r_dir = new[need_push] - skull_c[None, :]
            r_dir /= np.maximum(np.linalg.norm(r_dir, axis=1, keepdims=True), 1e-8)
            new[need_push] = skull_c[None, :] + r_dir * min_r[need_push, None]

    def score(H):
        Vt = V.copy(); Vt[idx] = H; return np.mean([_iou(BC._sil(Vt, F, v["K"], v["R"], v["t"], *v["ref"].shape), v["ref"]) for v in views])
    s0, s1 = score(hv), score(new)
    log(f"hair silhouette fit: mean head-view IoU {s0:.3f} -> {s1:.3f} over {len(views)} views")
    return new.astype(np.float32) if s1 > s0 + 0.005 else hair_verts
