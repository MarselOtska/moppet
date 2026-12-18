"""Oracle-camera sweep of approach B/S hyper-parameters on GT subject 2001 (diagnostic; cameras are the TRUE ones)."""
import sys, json, itertools, pathlib, numpy as np
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"src")); sys.path.insert(0, str(root/"eval"))
import run_approach_b as R, tier_b as B
s = 2001
gt = np.load(root/f"eval/synthetic_gt/gt_{s}/gt_head.npz"); cams = json.load(open(root/f"eval/synthetic_gt/gt_{s}/cameras_gt.json"))
res = []
for spec, cont, lm, out, lap in itertools.product((50, 500, 5000), (0.3, 1.0), (0.0, 0.1), (0.05,), (0.0, 2e3)):
    w = dict(spec=spec, cont=cont, lm=lm, out=out, lap=lap, reg=0.0)
    try:
        R.run(s, tag="SWP_", oracle=True, basis_k=300, lbfgs=True, iters=30, w=w)
        pr = np.load(root/f"out/SWP_{s}/02_face/face_fitted.npz"); b = B.tier_b(pr["verts"], pr["faces"], gt["verts"], gt["faces"], cams=cams)
        r = dict(w=w, mean=round(b["mean_mm"], 2), p95=round(b["p95_mm"], 2), mean_vis=round(b["mean_vis_mm"], 2), p95_vis=round(b["p95_vis_mm"], 2))
    except Exception as e: r = dict(w=w, err=repr(e)[:200])
    print(r, flush=True); res.append(r)
json.dump(res, open(root/"out/sweep_oracle.json", "w"), indent=1)
