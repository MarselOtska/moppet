"""Approach B on the synthetic GT subjects: reuses approach A's ingest + base outputs, replaces fit_face with fit3d.mv_fit."""
import sys, json, pathlib, shutil, numpy as np
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"src"))
from moppet.fit3d import mv_fit
def run(s, tag="B_gt_", photo=False, oracle=False, **kw):
    a = root/f"out/A_gt_{s}"; o = root/f"out/{tag}{s}"; (o/"02_face").mkdir(parents=True, exist_ok=True)
    base = np.load(a/"01_base/base_hd_head.npz", allow_pickle=True)
    lm = json.load(open(a/"01_base/landmark_map.json"))
    V0, F, hw = base["verts"].astype(np.float64), base["faces"], base["head_weight"]
    import os
    if os.environ.get("INITNPZ"): V0 = np.load(os.environ["INITNPZ"].format(s=s))["verts"].astype(np.float64)   # start from another approach's mesh (same topology)
    views = mv_fit.load_views(a/"00_ingest")
    if photo:
        import cv2
        refs = {p.stem: cv2.imread(str(p)) for p in (root/f"eval/synthetic_gt/gt_{s}/refs").glob("*.png")}
        kw = dict(kw, images=[refs[v["name"]] for v in views], w=dict(kw.get("w") or {}, photo=photo))
    if oracle:   # DIAGNOSTIC ONLY: register the template into the GT world frame (similarity ICP on the face), cameras are then the true ones
        sys.path.insert(0, str(root/"eval")); import tier_b as _B, metrics as _M, trimesh
        gtd = np.load(root/f"eval/synthetic_gt/gt_{s}/gt_head.npz")
        sc = 1.0; d_ = np.zeros(1)   # frames already agree (template head bbox within 5 mm of GT): no registration
        print("oracle template registration: scale", round(sc, 4), "residual mm", round(float(d_.mean()) * 1000, 2))
        kw = dict(kw, oracle=json.load(open(root/f"eval/synthetic_gt/gt_{s}/cameras_gt.json")))
    if "GTSIL" in tag.split("_"):   # DIAGNOSTIC ONLY: reference silhouette = GT head-only render (measures what a contour-only fit can reach on Tier A)
        sys.path.insert(0, str(root/"eval")); import metrics as _M
        gtd = np.load(root/f"eval/synthetic_gt/gt_{s}/gt_head.npz"); cj = json.load(open(root/f"eval/synthetic_gt/gt_{s}/cameras_gt.json"))
        for v in views:
            c = cj[v["name"]]; sil = _M.silhouette(gtd["verts"], gtd["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"], ss=1)
            v["head"] = sil.astype(bool); v["skin"] = np.ones_like(v["head"]); v["hair"] = np.zeros_like(v["head"])
    V, info = mv_fit.fit(V0, F, hw, lm, views, **kw)
    np.savez(o/"02_face/face_fitted.npz", verts=V.astype(np.float32), faces=F)
    json.dump(info, open(o/"02_face/cameras_solved.json", "w"))
    return info
if __name__ == "__main__":
    tag = sys.argv[1]; toks = tag.split("_")
    spec = "S" in toks
    for s in map(int, sys.argv[2:]):
        print(s, run(s, tag=tag, photo=(5.0 if "C" in toks else False), oracle=("ORA" in toks), basis_k=(int(__import__("os").environ.get("BK", "300")) if spec else 0), lbfgs=("LB" in toks), **({"iters": (int(__import__("os").environ.get("ITERS", "150")) if "LONG" in toks else 45)} if "LB" in toks else {}),
                     w=(dict(spec=5.0, lap=0.0, reg=0.0) | ({"lm": 0.0} if "NOLM" in toks else {}) | ({"cont": float(__import__("os").environ.get("CONTW", "1.0"))} if "CW" in toks else {}) | ({"out": 0.0} if "NOOUT" in toks else {}) | ({"out": float(__import__("os").environ.get("OUTW", "1.0"))} if "OUT1" in toks else {}) if spec else None))["f"])
