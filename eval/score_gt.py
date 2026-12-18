"""Score an approach's fitted head meshes on the synthetic GT subjects: Tier B (3D) and Tier A (reprojection, using the TRUE alpha
silhouette as the reference and the GT cameras only for evaluation)."""
import sys, json, pathlib, numpy as np, cv2
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import metrics as M, tier_b as B
root = pathlib.Path(__file__).resolve().parents[1]

def score(prefix, subjects=(2001, 2002, 2003, 2004, 2005), mesh_rel="02_face/face_fitted.npz"):
    rows = {}
    for s in subjects:
        gtd = root/f"eval/synthetic_gt/gt_{s}"; run = root/f"out/{prefix}{s}"
        f = run/mesh_rel
        if not f.exists(): rows[s] = None; continue
        gt = np.load(gtd/"gt_head.npz"); pr = np.load(f)
        cams = json.load(open(gtd/"cameras_gt.json"))
        if __import__('os').environ.get('CAMS'):   # prediction lives in the SOLVED-camera frame: bring it into the GT frame with the camera rig (centres), scale kept (rigid) or fitted (SIM)
            sc_ = json.load(open(__import__('os').environ['CAMS'].format(s=s))); common = [n for n in sc_ if n in cams and 'back' not in n]
            Ce = lambda cc: np.array([-np.array(cc[n]['R']).T @ np.array(cc[n]['t']) for n in common])
            A_, B_ = Ce(sc_), Ce(cams); Rm = sum(np.array(cams[n]['R']).T @ np.array(sc_[n]['R']) for n in common); U, _, Vt = np.linalg.svd(Rm); Rg = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt     # x_gt = Rg x_solved + tg, rotation from the camera ORIENTATIONS (well conditioned)
            ca, cb = A_.mean(0), B_.mean(0); k = float(np.linalg.norm(B_ - cb, axis=1).sum() / max(np.linalg.norm(A_ - ca, axis=1).sum(), 1e-9)) if __import__('os').environ.get('SIM') else 1.0; tg = cb - k * Rg @ ca     # SIM: the rig scale comes from the camera-centre spread (placement only; tier_b_sim then fits the head scale)
            pv = k * (pr['verts'] @ Rg.T) + tg
            pr = dict(verts=pv, faces=pr['faces'])
        vf = gtd/"gt_vis.npz"; gv = dict(np.load(vf)) if vf.exists() else None
        b = (B.tier_b_sim if __import__('os').environ.get('SIM') else B.tier_b)(pr["verts"], pr["faces"], gt["verts"], gt["faces"], cams=cams, gt_vis=gv); a = {}
        for name, c in cams.items():
            im = cv2.imread(str(gtd/f"{name}.png"), cv2.IMREAD_UNCHANGED); ref = im[..., 3] > 127
            sil = M.silhouette(pr["verts"], pr["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"])
            hd = M.silhouette(gt["verts"], gt["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"])
            a[name] = dict(iou_head=M.iou(sil, hd), chamfer_head_px=M.chamfer_px(sil, hd))   # head-only vs GT head-only render
        rows[s] = dict(tier_b=b, tier_a_head_only=a)
    return rows

if __name__ == "__main__":
    prefix = sys.argv[1]
    r = score(prefix)
    ok = [v["tier_b"] for v in r.values() if v]
    for s, v in r.items():
        print(s, "missing" if not v else {k: round(x, 3) for k, x in v["tier_b"].items() if k != "n"},
              "" if not v else {n[:5]: round(d["iou_head"], 4) for n, d in v["tier_a_head_only"].items()})
    if ok: print(f"MEAN over {len(ok)}: mean_mm={np.mean([o['mean_mm'] for o in ok]):.3f} p95_mm={np.mean([o['p95_mm'] for o in ok]):.3f} | visible-surface: mean={np.mean([o['mean_vis_mm'] for o in ok]):.3f} p95={np.mean([o['p95_vis_mm'] for o in ok]):.3f}" + (f" | OBSERVABLE (all-mesh occlusion): mean={np.mean([o['mean_obs_mm'] for o in ok]):.3f} p95={np.mean([o['p95_obs_mm'] for o in ok]):.3f}" if 'mean_obs_mm' in ok[0] else ''))
    json.dump(r, open(root/f"out/{prefix}scores.json", "w"), indent=1)
