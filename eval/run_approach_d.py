"""Approach D (dense photometric). Usage: run_approach_d.py <tag> <subjects...>   tag tokens: ORA = oracle (true) cameras."""
import sys, json, pathlib, numpy as np, cv2
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"src"))
from moppet.fit3d import dense_fit, mv_fit
def run(s, tag, oracle, **kw):
    a = root/f"out/A_gt_{s}"; o = root/f"out/{tag}{s}"; (o/"02_face").mkdir(parents=True, exist_ok=True)
    base = np.load(a/"01_base/base_hd_head.npz", allow_pickle=True); V0, F, hw = base["verts"].astype(np.float64), base["faces"], base["head_weight"]
    views = mv_fit.load_views(a/"00_ingest")
    refs = {p.stem: cv2.imread(str(p)) for p in (root/f"eval/synthetic_gt/gt_{s}/refs").glob("*.png")}
    vs = [dict(name=v["name"], img=refs[v["name"]], skin=v["skin"]) for v in views if v["kind"] != "back"]
    g = json.load(open(root/f"eval/synthetic_gt/gt_{s}/cameras_gt.json"))
    assert oracle, "solved-camera path not wired yet"
    cams = {k: (np.array(g[k]["R"]), np.array(g[k]["t"])) for k in g}; K = np.array(g[vs[0]["name"]]["K"])
    Ks = {k: np.array(g[k]["K"]) for k in g}
    V = dense_fit.fit(V0, F, hw, vs, cams, K, Ks=Ks, raw=("RAW" in tag.split("_")), **kw)
    np.savez(o/"02_face/face_fitted.npz", verts=V.astype(np.float32), faces=F)
if __name__ == "__main__":
    tag = sys.argv[1]
    for s in map(int, sys.argv[2:]): run(s, tag, oracle="ORA" in tag.split("_"))
