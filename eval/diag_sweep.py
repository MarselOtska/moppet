"""Diagnostic: guided plane-sweep (patch NCC) around the template surface, TRUE cameras. Keypoints = SIFT in the reference view. Reports 3D error of the argmax-depth points."""
import sys, json, numpy as np, cv2, torch, pathlib
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval")); sys.path.insert(0, str(root/"src"))
import metrics as M
from moppet.fit3d.sfs_fit import id_buffer
dev = "cuda"
def load(s, n):
    d = root/f"eval/synthetic_gt/gt_{s}"; c = json.load(open(d/"cameras_gt.json"))[n]
    im = cv2.imread(str(d/"refs"/f"{n}.png")); al = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127
    return dict(img=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255., al=al, K=np.array(c["K"]), R=np.array(c["R"]), t=np.array(c["t"]), W=c["width"], H=c["height"])
def sample(img_t, uv, W, H):
    g = torch.stack([uv[..., 0] / (W - 1) * 2 - 1, uv[..., 1] / (H - 1) * 2 - 1], -1)
    return torch.nn.functional.grid_sample(img_t, g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="border").reshape(uv.shape[:-1])
def run(s, ref="03-01-front-head", others=("03-02-45-degree-head",), half=7, span=0.012, step=0.00025, scale=1.0, template="A", sigma=0.0, nkp=3000):
    gt = np.load(root/f"eval/synthetic_gt/gt_{s}/gt_head.npz")
    base = np.load(root/f"out/A_gt_{s}/01_base/base_hd_head.npz"); V0, F0, hw = base["verts"].astype(np.float32), base["faces"], base["head_weight"]
    act = np.flatnonzero(hw > .5); amap = -np.ones(len(V0), int); amap[act] = np.arange(len(act)); Fs = amap[F0]; Fs = Fs[(Fs >= 0).all(1)]
    if template == "GT":   # calibration: template = ground truth, so the argmax depth offset should be ~0 if the cue/camera/render are consistent
        act = np.arange(len(gt["verts"])); V0 = gt["verts"].astype(np.float32); Fs = gt["faces"]
    X = torch.tensor(V0[act], device=dev); Ft = torch.tensor(Fs, dtype=torch.long, device=dev)
    A = load(s, ref); Os = [load(s, n) for n in others]
    Kt = lambda v: torch.tensor(v["K"], dtype=torch.float32, device=dev); Rt = lambda v: torch.tensor(v["R"], dtype=torch.float32, device=dev); tt = lambda v: torch.tensor(v["t"], dtype=torch.float32, device=dev)
    idb, bary = id_buffer(X, Ft, Kt(A), Rt(A), tt(A), A["W"], A["H"], smax=40)
    det = cv2.SIFT_create(nfeatures=nkp, contrastThreshold=0.005); kp = det.detect((A["img"] * 255).astype(np.uint8), cv2.erode(A["al"].astype(np.uint8), np.ones((15, 15), np.uint8)))
    pts = np.array([k.pt for k in kp], np.float32); pi = pts.round().astype(int); idv = idb.reshape(A["H"], A["W"]).cpu().numpy()[pi[:, 1], pi[:, 0]]; pts = pts[idv >= 0]; pi = pi[idv >= 0]; idv = idv[idv >= 0]
    fn = torch.nn.functional.normalize(torch.linalg.cross(X[Ft[:, 1]] - X[Ft[:, 0]], X[Ft[:, 2]] - X[Ft[:, 0]]), dim=-1)
    P3 = (X[Ft[torch.tensor(idv, device=dev)]] * bary.reshape(A["H"], A["W"], 3)[pi[:, 1], pi[:, 0]][..., None]).sum(1)    # template surface points (world)
    nrm = fn[torch.tensor(idv, device=dev)]
    cam = -Rt(A).T @ tt(A); ray = torch.nn.functional.normalize(P3 - cam, dim=-1); d0 = (P3 - cam).norm(dim=-1)
    # patch offsets in the reference image
    o = torch.arange(-half, half + 1, device=dev, dtype=torch.float32); oy, ox = torch.meshgrid(o, o, indexing="ij"); off = torch.stack([ox, oy], -1).reshape(-1, 2)     # (P,2)
    pt = torch.tensor(pts, device=dev); uvA = pt[:, None, :] + off[None]                                                                                        # (N,P,2)
    rd = torch.cat([uvA, torch.ones_like(uvA[..., :1])], -1) @ torch.linalg.inv(Kt(A)).T @ Rt(A)                                                                 # world ray dirs (N,P,3)
    imA = torch.tensor(A["img"], device=dev)[None, None]; ia = sample(imA, uvA, A["W"], A["H"])
    deltas = torch.arange(-span, span + 1e-9, step, device=dev); best_score = torch.zeros(len(pt), len(deltas), device=dev)
    for ob in Os:
        imB = torch.tensor(ob["img"], device=dev)[None, None]
        for j, dl in enumerate(deltas):
            Pc = cam + ray * (d0 + dl)[:, None]                                                                                        # (N,3) center on ray at depth d0+dl
            den = (rd * nrm[:, None]).sum(-1).clamp(min=0.15) if False else (rd * nrm[:, None]).sum(-1)
            lam = ((Pc - cam)[:, None] * nrm[:, None]).sum(-1) / torch.where(den.abs() < 1e-3, torch.full_like(den, 1e-3), den)          # plane through Pc with normal nrm
            Pp = cam + rd * lam[..., None]; pc = Pp @ Rt(ob).T + tt(ob); uvB = (pc @ Kt(ob).T); uvB = uvB[..., :2] / uvB[..., 2:3]
            ib = sample(imB, uvB, ob["W"], ob["H"]); a = ia - ia.mean(1, keepdim=True); b = ib - ib.mean(1, keepdim=True)
            ncc = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-6); best_score[:, j] += ncc / len(Os)
    k = best_score.argmax(1); pk = best_score.max(1).values; dsel = deltas[k]
    Pbest = (cam + ray * (d0 + dsel)[:, None]).cpu().numpy(); Ptmpl = P3.cpu().numpy()
    sel = pk.cpu().numpy() > 0.0
    e_b = M.point_triangle_dist(Pbest, gt["verts"], gt["faces"], k=32) * 1000; e_t = M.point_triangle_dist(Ptmpl, gt["verts"], gt["faces"], k=32) * 1000
    out = {}
    for thr in (0.0, 0.8, 0.9, 0.95):
        m = pk.cpu().numpy() > thr
        if m.sum() > 20: out[f"ncc>{thr}"] = dict(n=int(m.sum()), sweep_mean=float(e_b[m].mean()), sweep_med=float(np.median(e_b[m])), template_mean=float(e_t[m].mean()), frac_sweep_lt0p5=float((e_b[m] < .5).mean()))
    return out
if __name__ == "__main__":
    for tmpl in ("GT", "A"):
        o = run(2001, template=tmpl); print(tmpl, json.dumps(o))
