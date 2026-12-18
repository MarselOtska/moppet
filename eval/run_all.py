"""Run every evaluation and print ONE summary table. Thresholds are read from eval/thresholds.yaml (never edited; diffed against the brief first).
Subject sets: reference subjects (eval/synthetic/subj_100x/refs, no GT) and synthetic GT subjects (eval/synthetic_gt/gt_200x).
A check that has not been run for a subject is printed as NOT RUN and counts as a FAIL."""
import sys, json, subprocess, pathlib, argparse, numpy as np, yaml, cv2
root = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root/"eval")); sys.path.insert(0, str(root/"src"))
import metrics as M, tier_b as B
T = yaml.safe_load(open(root/"eval/thresholds.yaml"))
ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="N1_full_"); ap.add_argument("--asset", default=str(root/"runs/vela_marr/04_hair/character_final.glb")); ap.add_argument("--skip-rom", action="store_true")
a = ap.parse_args()

print("== thresholds diff vs brief =="); r = subprocess.run([sys.executable, str(root/"eval/check_thresholds.py")], capture_output=True, text=True); print(r.stdout.strip()); 
ok_thr = "MATCH" in r.stdout and r.returncode == 0

def lm_err(pred, gt, cam, fp, fg, bary):
    def p(v, fidx):
        P = (v[fidx] * bary[..., None]).sum(1); uv, _ = M.project(P, np.array(cam["K"]), np.array(cam["R"]), np.array(cam["t"]))
        return uv
    return float(np.linalg.norm(p(pred, fp) - p(gt, fg), axis=1).mean())

rows = []
lm_map = None
for s in range(2001, 2006):
    d = root/f"eval/synthetic_gt/gt_{s}"; f = root/f"out/{a.prefix}{s}/02_face/face_fitted.npz"
    row = dict(subject=f"gt_{s}", kind="synthetic")
    if not f.exists(): rows.append(dict(row, status="NO MESH")); continue
    gt = np.load(d/"gt_head.npz"); pr = np.load(f); cams = json.load(open(d/"cameras_gt.json"))
    gvf = d/"gt_vis.npz"; b = B.tier_b(pr["verts"], pr["faces"], gt["verts"], gt["faces"], cams=cams, gt_vis=(dict(np.load(gvf)) if gvf.exists() else None))
    ious, chs, lms = [], [], []
    lmj = json.load(open(root/f"out/{a.prefix}{s}/01_base/landmark_map.json")); fi = np.array(lmj["face_idx"]); bc = np.array(lmj["bary"]) if "bary" in lmj else None
    for n, c in cams.items():
        im = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_UNCHANGED); ref = im[..., 3] > 127
        sil = M.silhouette(pr["verts"], pr["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"])
        hd = M.silhouette(gt["verts"], gt["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"])
        ious.append(M.iou(sil, hd)); chs.append(M.chamfer_px(sil, hd))
        if bc is not None:
            lms.append(lm_err(pr["verts"], gt["verts"], c, pr["faces"][fi], gt["faces"][fi], bc))
    sv = None; fsv = root/f"out/{a.prefix.replace("full","sv")}{s}/02_face/face_fitted.npz"
    if fsv.exists():
        q = np.load(fsv); sv = B.tier_b(q["verts"], q["faces"], gt["verts"], gt["faces"], cams={k: v for k, v in cams.items() if k.startswith("03-01")})["mean_mm"]
    tc = None; fl = root/f"out/{a.prefix.replace("full","loo45")}{s}/02_face/face_fitted.npz"
    if fl.exists():
        q = np.load(fl); c = cams["03-02-45-degree-head"]
        sil = M.silhouette(q["verts"], q["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"])
        hd = M.silhouette(gt["verts"], gt["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["height"], c["width"]); tc = M.iou(sil, hd)
    row.update(tierB_mean=b["mean_mm"], tierB_p95=b["p95_mm"], tierB_obs=b.get("mean_obs_mm"), iou_min=min(ious), iou_mean=float(np.mean(ious)), chamfer_max=max(chs),
               lm_px=(max(lms) if lms else None), tierC=tc, single_view_mm=sv)
    rows.append(row)
def ref_row(s):
    run = root/f"out/REF_full_{s}"; f = run/"02_face/face_fitted.npz"; row = dict(subject=f"subj_{s}", kind="reference")
    if s == 1002: return dict(row, status="N/A (non-human subject per project owner, 2026-12-08: a human head template/landmark frame does not apply; not counted)")
    full = next((root/f"out/{r}/subj_{s}" for r in ("full7", "full6", "full5", "full4", "full3", "full2", "full") if (root/f"out/{r}/subj_{s}/05_eval/cameras_all.json").exists()), root/f"out/full/subj_{s}")
    if (full/"04_hair/character_final.glb").exists():      # faithful row: the shipped character (head+hair+body) against EVERY input image of the reference set
        import tier_a as TA
        rr = TA.tier_a(full)
        if not rr: return dict(row, status="FAIL: pipeline produced no solved cameras (views not classified: unnamed/off-pose images)")
        lms_ = [v["landmark_px"] for v in rr.values() if "landmark_px" in v]
        tc = None
        loo = next((root/f"out/{r}/subj_{s}/04_hair/character_final.glb" for r in ("full7_loo45", "full6_loo45", "full5_loo45", "full4_loo45") if (root/f"out/{r}/subj_{s}/04_hair/character_final.glb").exists()), root/f"out/full4_loo45/subj_{s}/04_hair/character_final.glb")      # Tier C: pipeline run WITHOUT the 45-degree view, scored on that held-out view
        if loo.exists():
            cj = json.load(open(full/("05_eval/cameras_all.json" if (full/"05_eval/cameras_all.json").exists() else "02_face/cameras.json")))
            kk = [n for n in cj if "03-02" in n or "03-45-right" in n]
            if kk:
                import tier_a as TA2
                V_, F_, _h = TA2.load_glb_zup(loo); c = cj[kk[0]]; Wd, Hd = c["width"], c["height"]
                sil = M.silhouette(V_, F_, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), Hd, Wd); ref = cv2.imread(str(pathlib.Path(c["masks_dir"])/"head_silhouette.png"), 0) > 127
                tc = M.iou(sil, ref)
        return dict(row, iou_min=min(v["iou"] for v in rr.values()), chamfer_max=max(v["chamfer_px"] for v in rr.values()), lm_px=(max(lms_) if lms_ else None),
                    tierB_mean=None, tierB_p95=None, tierC=tc, single_view_mm=None, n_images=len(rr))
    if not f.exists(): return dict(row, status="NOT RUN (non-human / no head-view set)" if s > 1003 else "NOT RUN")
    q = np.load(f); cams = json.load(open(run/"02_face/cameras.json")); ious, chs, lms = [], [], []
    lmj = json.load(open(run/"01_base/landmark_map.json")); fi = np.array(lmj["face_idx"]); bc = np.array(lmj["bary"]); P3 = (q["verts"][q["faces"][fi]] * bc[..., None]).sum(1)
    for n, c in cams.items():
        K, R, t = np.array(c["K"]), np.array(c["R"]), np.array(c["t"]); W, H = c["width"], c["height"]
        sil = M.silhouette(q["verts"], q["faces"], K, R, t, H, W); ref = cv2.imread(str(pathlib.Path(c["masks_dir"])/"head_silhouette.png"), 0) > 127
        sc = 2048 / max(W, H); r2 = lambda m: cv2.resize(m.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST) > 0
        ious.append(M.iou(r2(sil), r2(ref))); chs.append(M.chamfer_px(r2(sil), r2(ref)))
        lp = pathlib.Path(c.get("landmarks_path") or run/f"00_ingest/{n}/landmarks.npy")
        if lp.exists():
            rl = np.load(lp)[:len(P3)]; rl = rl * [W, H] if rl.max() <= 1.5 else rl; uv, _ = M.project(P3, K, R, t); ok = np.array(lmj["ray_hit"], bool)[:len(rl)]
            lms.append(M.landmark_err_px(uv[:len(rl)][ok], rl[ok]) * sc)
    tc = None; fl = root/f"out/REF_loo45_{s}/02_face/face_fitted.npz"
    if fl.exists():
        k = [n for n in cams if "03-02" in n]
        if k:
            c = cams[k[0]]; q2 = np.load(fl); W, H = c["width"], c["height"]
            sil = M.silhouette(q2["verts"], q2["faces"], np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), H, W); ref = cv2.imread(str(pathlib.Path(c["masks_dir"])/"head_silhouette.png"), 0) > 127
            tc = M.iou(sil, ref)
    return dict(row, iou_min=min(ious), chamfer_max=max(chs), lm_px=(max(lms) if lms else None), tierB_mean=None, tierB_p95=None, tierC=tc, single_view_mm=None)
for s in range(1001, 1006): rows.append(ref_row(s))

thB = T["tier_b"]["multi_view"]; thA = T["tier_a"]; thC = T["tier_c"]
def mark(v, ok): return "n/a" if v is None else (f"{v:.3f}" + (" ok" if ok else " FAIL"))
print("\n== per-subject tiers (head-only silhouettes; Tier B face region, rigid ICP, exact point-to-triangle) ==")
print(f"{'subject':10s} {'IoU min (>=%.3f)'%thA['silhouette_iou_min']:>20s} {'chamfer px (<=%.1f)'%thA['contour_chamfer_px_max']:>20s} {'landmark px (<=%.1f)'%thA['landmark_err_px_max']:>21s} {'B mean mm (<=%.1f)'%thB['mean_mm_max']:>19s} {'B p95 mm (<=%.1f)'%thB['p95_mm_max']:>18s} {'Tier C (>=%.2f)'%thC['heldout_iou_min']:>16s}")
all_ok = ok_thr
for r in rows:
    if "status" in r: print(f"{r['subject']:10s} {r['status']}"); all_ok = all_ok and r["status"].startswith("N/A"); continue
    r["kind"] == "reference" and r.update(tierB_mean=None, tierB_p95=None)
    c = [r["iou_min"] >= thA["silhouette_iou_min"], r["chamfer_max"] <= thA["contour_chamfer_px_max"], r["lm_px"] is not None and r["lm_px"] <= thA["landmark_err_px_max"],
         r["tierB_mean"] is not None and r["tierB_mean"] <= thB["mean_mm_max"], r["tierB_p95"] is not None and r["tierB_p95"] <= thB["p95_mm_max"],
         r.get("tierC") is not None and r["tierC"] >= thC["heldout_iou_min"]]
    if r["kind"] == "synthetic": c.append(r.get("single_view_mm") is not None and r["single_view_mm"] <= T["tier_b"]["single_view"]["mean_mm_target"])
    if r["kind"] == "reference": c[3] = c[4] = True      # Tier B needs GT meshes: applies to the synthetic set only
    all_ok &= all(c)
    print(f"{r['subject']:10s} {mark(r['iou_min'],c[0]):>20s} {mark(r['chamfer_max'],c[1]):>20s} {mark(r['lm_px'],c[2]):>21s} {mark(r['tierB_mean'],c[3]):>19s} {mark(r['tierB_p95'],c[4]):>18s} {mark(r.get('tierC'),c[5]) if r.get('tierC') is not None else 'NOT RUN FAIL':>16s}" + (f"   single-view B {mark(r.get('single_view_mm'), c[6])} mm (<=1.5, prior-based depth) | B observable-surface mean {r.get('tierB_obs') or float('nan'):.3f}" if r["kind"] == "synthetic" else "   (no GT: Tier B n/a)"))

print("\n== asset checks on", a.asset, "==")
res = {}
try:
    import mesh_checks as MC; m = MC.check_mesh(a.asset); res["mesh validity (manifold, self-intersection, UV)"] = m["passed"]
except Exception as e: res["mesh validity"] = f"ERROR {e!r}"[:120]
try:
    import export_checks as EC; e = EC.check_exports(a.asset, str(root/"out/export_check")); res["export load (gltf/three/blender/fbx/usd)"] = e["passed"]
except Exception as e: res["export load"] = f"ERROR {e!r}"[:120]
try:
    import blendshape_checks as BC
    ap_ = pathlib.Path(a.asset).resolve()
    cand_npz = [ap_.parent / "face_fitted_clean.npz", ap_.parent.parent / "02_face/face_fitted.npz", root/"runs/vela_marr/02_face/face_fitted.npz"]
    npz = next((p for p in cand_npz if p.exists()), root/"runs/vela_marr/02_face/face_fitted.npz")
    cand_blend = [ap_.with_suffix(".blend"), ap_.parent / "character_final.blend"]
    bp = next((str(p) for p in cand_blend if p.exists()), None)
    cand_lm = [ap_.parent.parent / "01_base/landmark_map.json", root/"assets/landmark_map_mpfb2_hd_canonical.json"]
    lmp = next((str(p) for p in cand_lm if p.exists()), None)
    bsr = BC.check_blendshapes(str(npz), a.asset, landmark_map_path=lmp, blend_path=bp, run_rom=not a.skip_rom); res["blendshapes (52 ARKit, lips/lids, ROM)"] = bsr["verdict"]["pass"]
except Exception as e: res["blendshapes"] = f"ERROR {e!r}"[:120]
for k, v in res.items(): print(f"  {k:55s} {'PASS' if v is True else 'FAIL' if v is False else v}"); all_ok &= (v is True)
print("\nOVERALL:", "ALL THRESHOLDS MET" if all_ok else "NOT MET (see rows marked FAIL / NOT RUN / n/a)")
json.dump(dict(rows=rows, checks={k: v for k, v in res.items()}, overall=bool(all_ok)), open(root/"out/run_all.json", "w"), indent=1, default=str)
sys.exit(0 if all_ok else 1)
