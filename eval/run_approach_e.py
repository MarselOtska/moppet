"""Approach E (shape-from-shading, SH lighting). Usage: run_approach_e.py <tag> <subjects...>  (ORA in tag = true cameras)"""
import sys, json, pathlib, numpy as np, cv2
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"src"))
from moppet.fit3d import sfs_fit, mv_fit
def run(s, tag, **kw):
    a = root/f"out/A_gt_{s}"; o = root/f"out/{tag}{s}"; (o/"02_face").mkdir(parents=True, exist_ok=True)
    base = np.load(a/"01_base/base_hd_head.npz", allow_pickle=True); V0, F, hw = base["verts"].astype(np.float64), base["faces"], base["head_weight"]
    views = mv_fit.load_views(a/"00_ingest"); refs = {p.stem: cv2.imread(str(p)) for p in (root/f"eval/synthetic_gt/gt_{s}/refs").glob("*.png")}
    g = json.load(open(root/f"eval/synthetic_gt/gt_{s}/cameras_gt.json"))
    vs = [dict(name=v["name"], img=refs[v["name"]], skin=v["skin"]) for v in views]
    cams = {k: (np.array(g[k]["R"]), np.array(g[k]["t"])) for k in g}; Ks = {k: np.array(g[k]["K"]) for k in g}
    V = sfs_fit.fit(V0, F, hw, vs, cams, Ks, **{**dict(lr=float(__import__("os").environ.get("SFS_LR", "2e-5"))), **kw}); np.savez(o/"02_face/face_fitted.npz", verts=V.astype(np.float32), faces=F)
if __name__ == "__main__":
    for s in map(int, sys.argv[2:]): run(s, sys.argv[1])
