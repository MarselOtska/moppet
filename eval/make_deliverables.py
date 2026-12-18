"""Per-subject deliverables from a finished pipeline run: exports (glb + fbx + usd), turntable (gif + contact sheet), overlay + silhouette-error heatmaps, metrics JSON.
Usage: python eval/make_deliverables.py <run_dir> [<out_dir>]   (default <run_dir>/06_deliver)"""
import sys, json, pathlib, shutil, subprocess, os
import numpy as np, cv2
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "eval"))
BLENDER = os.environ.get("MOPPET_BLENDER") or r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def turntable(glb, out, frames=24, res=512):
    out.mkdir(parents=True, exist_ok=True); cfg = out / "_tt_cfg.json"; cfg.write_text(json.dumps(dict(glb=str(glb), out_dir=str(out), frames=frames, res=res)))
    subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(ROOT / "blender/render_turntable.py"), "--", str(cfg), str(out / "_tt_res.json")], check=True, capture_output=True, timeout=1800)
    for part in ("body", "head"):
        fr = [Image.open(out / f"turntable_{part}_{i:03d}.png").convert("P", palette=Image.ADAPTIVE) for i in range(frames)]
        fr[0].save(out / f"turntable_{part}.gif", save_all=True, append_images=fr[1:], duration=70, loop=0)
        sheet = np.hstack([np.array(Image.open(out / f"turntable_{part}_{i:03d}.png").convert("RGB").resize((256, 256))) for i in range(0, frames, frames // 8)])
        cv2.imwrite(str(out / f"turntable_{part}_sheet.png"), sheet[..., ::-1])
        for i in range(frames): (out / f"turntable_{part}_{i:03d}.png").unlink()


def error_heatmaps(run, out):
    """Silhouette-error maps at every solved camera: green = mesh and reference agree, red = reference only, blue = mesh only (the 'heatmap' for subjects without 3D ground truth)."""
    import trimesh
    from moppet.fit3d.body_cam import _sil
    cam_p = run / "05_eval/cameras_all.json"
    if not cam_p.exists():
        cam_p = run / "02_face/cameras.json"
    cams = json.load(open(cam_p)); glb = run / "04_hair/character_final.glb"; sc = trimesh.load(str(glb), process=False); Vs, Fs, off = [], [], 0
    for n, g in sc.geometry.items():
        v = np.asarray(g.vertices, float); Vs.append(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)); Fs.append(np.asarray(g.faces) + off); off += len(v)
    V, F = np.concatenate(Vs), np.concatenate(Fs); rows = []; (out / "heatmaps").mkdir(parents=True, exist_ok=True)
    for n, c in cams.items():
        mp = pathlib.Path(c.get("masks_dir", "")) / "head_silhouette.png"
        if not mp.exists() or not c.get("image_path"): continue
        ref = cv2.imread(str(mp), 0) > 127; im = cv2.imread(c["image_path"]); h, w = ref.shape
        s = _sil(V, F, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), h, w); ov = im.copy(); ov[ref & ~s] = (0, 0, 255); ov[s & ~ref] = (255, 0, 0); ov[s & ref] = (0, 200, 0)
        img = cv2.addWeighted(im, 0.45, ov, 0.55, 0); iou = float((s & ref).sum() / max((s | ref).sum(), 1))
        cv2.putText(img, f"{n[:40]}  IoU {iou:.3f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in n); cv2.imwrite(str(out / "heatmaps" / f"{safe}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append(cv2.resize(img, (int(w * 360 / h), 360)))
    if rows:
        W = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]; k = 6
        sheet = np.vstack([np.hstack(rows[i:i + k] + [np.zeros_like(rows[0])] * (k - len(rows[i:i + k]))) for i in range(0, len(rows), k)]); cv2.imwrite(str(out / "silhouette_error_sheet.jpg"), sheet)


def main(run, out=None, frames=24):
    run = pathlib.Path(run).resolve(); out = pathlib.Path(out) if out else run / "06_deliver"; out.mkdir(parents=True, exist_ok=True)
    glb = run / "04_hair/character_final.glb"; shutil.copy(glb, out / "character.glb")
    import export_checks as EC                                          # also writes FBX + USD via Blender and verifies they load
    export_ok = False
    try:
        r = EC.check_exports(str(glb), str(out / "export"), keep_exports=True)
        json.dump(r, open(out / "export_check.json", "w"), indent=1, default=str)
        export_ok = bool(r.get("passed"))
    except Exception as e:
        print("export check failed:", e)
    turntable(glb, out / "turntable", frames=frames); error_heatmaps(run, out)
    m = run / "05_eval/metrics.json"
    if m.exists(): shutil.copy(m, out / "metrics.json")
    if not export_ok:
        print("deliverables written with FAILED export check to", out)
        sys.exit(2)
    print("deliverables written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
