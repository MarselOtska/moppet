"""Calibrate sweep_fit.sweep(): template = GT mesh (truth at delta 0). Error of the argmax point vs GT surface as a function of confidence (peak NCC, sharpness, view weight)."""
import sys, json, numpy as np, cv2, torch, pathlib
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval")); sys.path.insert(0, str(root/"src"))
import metrics as M
from moppet.fit3d import sweep_fit
def main(s=2001, span=0.008, perturb=0.0):
    d = root/f"eval/synthetic_gt/gt_{s}"; cj = json.load(open(d/"cameras_gt.json")); gt = np.load(d/"gt_head.npz")
    views = {}
    for n, c in cj.items():
        im = cv2.imread(str(d/"refs"/f"{n}.png")); al = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127
        views[n] = sweep_fit.make_view(im, al, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]))
    V = gt["verts"].astype(np.float32); X = torch.tensor(V + perturb * np.random.default_rng(0).normal(size=V.shape).astype(np.float32), device="cuda"); Ft = torch.tensor(gt["faces"], dtype=torch.long, device="cuda")
    out = []
    for rn in ("03-01-front-head", "03-02-45-degree-head", "03-03-profile-head"):
        others = [v for n, v in views.items() if n != rn]
        r = sweep_fit.sweep(X, Ft, views[rn], others, stride=6, span=span, step=0.0004, dev="cuda")
        e = M.point_triangle_dist(r["P"].cpu().numpy(), gt["verts"], gt["faces"], k=32) * 1000
        out.append((rn, r, e))
    for rn, r, e in out:
        ok = r["ok"].cpu().numpy(); pk = r["peak"].cpu().numpy(); sh = r["sharp"].cpu().numpy(); print(rn[:5], "points", len(e), "ok", int(ok.sum()))
        for pkt in (0.0, 0.7, 0.8, 0.9, 0.95):
            for sht in (0.0, 0.06, 0.12, 0.2):
                m = ok & (pk > pkt) & (sh > sht)
                if m.sum() > 30 and (pkt, sht) in ((0.0, 0.0), (0.7, 0.06), (0.8, 0.06), (0.8, 0.12), (0.9, 0.12), (0.9, 0.2), (0.95, 0.2)):
                    print(f"  peak>{pkt} sharp>{sht}: n={int(m.sum())} mean={e[m].mean():.3f} med={np.median(e[m]):.3f} p90={np.percentile(e[m],90):.3f} frac<0.5={float((e[m]<.5).mean()):.2f}")
if __name__ == "__main__": main()
