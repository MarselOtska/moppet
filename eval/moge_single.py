"""Single-view Tier B with a monocular geometry prior (MoGe via the local ComfyUI server). Depth is PRIOR-BASED (labelled as such).
Usage: python eval/moge_single.py <model> <subject...>   (front view only; fov from the true camera is given = known intrinsics, as a user-supplied EXIF/focal would be)"""
import sys, json, time, pathlib, urllib.request, urllib.parse, uuid, numpy as np, trimesh, cv2
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval"))
import tier_b as B, metrics as M
URL = "http://127.0.0.1:8188"
def post(path, data, headers=None): return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=headers or {}), timeout=120))
def upload(p, name):
    bd = uuid.uuid4().hex; body = (f'--{bd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + open(p, "rb").read() + f'\r\n--{bd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bd}--\r\n'.encode()
    return post("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={bd}"})["name"]
def run(model, name, fov, res=9):
    pr = {"1": {"class_type": "LoadImage", "inputs": {"image": name}}, "2": {"class_type": "LoadMoGeModel", "inputs": {"model_name": model}},
          "3": {"class_type": "MoGeInference", "inputs": {"moge_model": ["2", 0], "image": ["1", 0], "resolution_level": res, "fov_x_degrees": fov, "batch_size": 1, "force_projection": True, "apply_mask": False, "refine_steps": 3}},
          "4": {"class_type": "MoGePointMapToMesh", "inputs": {"moge_geometry": ["3", 0], "batch_index": 0, "decimation": 1, "discontinuity_threshold": 0.04, "texture": False}},
          "5": {"class_type": "SaveGLB", "inputs": {"mesh": ["4", 0], "filename_prefix": "mesh/moge_" + name.split(".")[0]}}}
    pid = post("/prompt", json.dumps({"prompt": pr}).encode(), {"Content-Type": "application/json"})["prompt_id"]
    for _ in range(600):
        h = json.load(urllib.request.urlopen(f"{URL}/history/{pid}")).get(pid)
        if h and h.get("status", {}).get("status_str"):
            if h["status"]["status_str"] != "success": raise RuntimeError(json.dumps(h["status"])[:800])
            return h["outputs"]
        time.sleep(2)
    raise TimeoutError
def score(model, s):
    d = root/f"eval/synthetic_gt/gt_{s}"; cams = json.load(open(d/"cameras_gt.json")); n = "03-01-front-head"; c = cams[n]
    K, R, t = np.array(c["K"]), np.array(c["R"]), np.array(c["t"]); W, H = c["width"], c["height"]
    nm = upload(d/"refs"/f"{n}.png", f"gt{s}_front.png"); fov = float(np.degrees(2 * np.arctan(W / (2 * K[0, 0]))))
    out = run(model, nm, fov); info = next(iter(out["5"].values()))[0] if "5" in out else None
    if info is None: raise RuntimeError(f"no SaveGLB output: {json.dumps(out)[:300]}")
    cand = [pathlib.Path(p) for p in (f"{pathlib.Path.home().as_posix()}/AppData/Local/Comfy-Desktop/ComfyUI-Installs/Battlestation/output/{info.get('subfolder','')}/{info['filename']}",)]
    glb = next((p for p in cand if p.exists()), None) or next(iter((pathlib.Path.home() / "AppData/Local/Comfy-Desktop").rglob(info["filename"])))
    m = trimesh.load(glb, force="mesh"); V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    gt = np.load(d/"gt_head.npz"); alpha = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127
    best = None; base = np.load(root/f"out/A_gt_{s}/01_base/base_hd_head.npz"); hv = base["verts"][base["head_weight"] > .5]; head_w = float(np.ptp(hv[hv[:, 2] > np.percentile(hv[:, 2], 40)][:, 0]))   # template head width (prior)
    for name, T in (("gl->opencv", np.diag([1, -1, -1.0])), ("opencv", np.eye(3))):
        Vc = V @ T.T
        if np.median(Vc[:, 2]) <= 0: continue
        Kn = K.copy(); uv0 = (Vc @ Kn.T); uv0 = uv0[:, :2] / uv0[:, 2:3]
        ok0 = (uv0[:, 0] >= 0) & (uv0[:, 0] < W) & (uv0[:, 1] >= 0) & (uv0[:, 1] < H); ok0[ok0] = alpha[uv0[ok0, 1].astype(int), uv0[ok0, 0].astype(int)]
        pts = Vc[ok0]; top = pts[pts[:, 1] < np.percentile(pts[:, 1], 50)]; sc = head_w / float(np.ptp(top[:, 0]) * 0.97)   # scale so the masked head's width equals the template head width
        Vc = Vc * sc; uv = (Vc @ K.T); uv = uv[:, :2] / uv[:, 2:3]; ok = (Vc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ok[ok] = alpha[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        if ok.sum() < 5000: continue
        keep = ok[F].all(1); vm = np.full(len(V), -1); vm[ok] = np.arange(ok.sum()); Fk = vm[F[keep]]; Vw = (Vc[ok] - t) @ R
        try: r = B.tier_b(Vw, Fk, gt["verts"], gt["faces"], cams={n: c})
        except Exception as e: print(s, name, "scorer error", repr(e)[:100]); continue
        print(s, name, "scale", round(sc, 3), {k: round(v, 3) for k, v in r.items() if k != "n"})
        if best is None or r["mean_vis_mm"] < best[1]["mean_vis_mm"]: best = (name, r)
    return best
if __name__ == "__main__":
    model = sys.argv[1]
    for s in map(int, sys.argv[2:]): print("BEST", s, score(model, s))
