"""Tier A: reprojection metrics for every input image of a subject. Reads a run dir's fitted mesh + cameras."""
import json, sys, pathlib, numpy as np, cv2
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import metrics as M

def load_glb_zup(path):
    """All geometry of a glb merged, converted from glTF Y-up to Z-up. Returns V, F, head_vertex_slice."""
    import trimesh
    sc = trimesh.load(str(path)); Vs, Fs, off, head = [], [], 0, None
    for n, g in sc.geometry.items():
        v = np.asarray(g.vertices, np.float64); v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
        if n.startswith("base"): head = slice(off, off + len(v))
        Vs.append(v); Fs.append(np.asarray(g.faces) + off); off += len(v)
    return np.concatenate(Vs), np.concatenate(Fs), head

def tier_a(run, glb=None):
    run = pathlib.Path(run)
    V, F, head = load_glb_zup(glb or run/"04_hair/character_final.glb")
    ca = run/"05_eval/cameras_all.json"      # landmark-solved cameras + silhouette-orbit cameras for the views without usable landmarks
    cams = json.load(open(ca if ca.exists() else run/"02_face/cameras.json"))
    P3 = hit = None
    dz_p = run/"02_face/face_fitted.npz"
    lm_p = run/"01_base/landmark_map.json"
    if dz_p.exists() and lm_p.exists():
        dz = np.load(dz_p); V_head = dz["verts"]; Fh = dz["faces"]
        lm = json.load(open(lm_p))
        fi = np.array(lm["face_idx"]); bary = np.array(lm["bary"]); hit = np.array(lm["ray_hit"], bool)
        P3 = (V_head[Fh[fi]] * bary[..., None]).sum(1)
    rows = {}
    for name, c in cams.items():
        K, R, t = np.array(c["K"]), np.array(c["R"]), np.array(c["t"])
        W, H = c["width"], c["height"]
        sil = M.silhouette(V, F, K, R, t, H, W)
        ref = cv2.imread(str(pathlib.Path(c["masks_dir"])/"head_silhouette.png"), 0) > 127
        s = 2048 / max(W, H)       # normalise to 2048 long edge
        sil2 = cv2.resize(sil.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
        ref2 = cv2.resize(ref.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
        row = dict(iou=M.iou(sil2, ref2), chamfer_px=M.chamfer_px(sil2, ref2))
        lp = c.get("landmarks_path") or str(run/f"00_ingest/{name}/landmarks.npy")
        if P3 is not None and pathlib.Path(lp).exists() and c.get("method") != "silhouette_orbit":      # landmarks are only meaningful against landmark-solved cameras
            ref_lm = np.load(lp)[:len(P3)]
            if ref_lm.max() <= 1.5: ref_lm = ref_lm * [W, H]
            uv, _ = M.project(P3, K, R, t)
            ok = hit[:len(ref_lm)]
            row["landmark_px"] = M.landmark_err_px(uv[:len(ref_lm)][ok], ref_lm[ok]) * s
        rows[name] = row
    return rows

def classify_view(name: str) -> str:
    """Classify an ingested reference image name into a semantic reference category."""
    s = name.lower()
    if s.startswith("05-") or any(k in s for k in ("_ah", "-ah", "_oo", "-oo", "_ee", "-ee", "_fv", "-fv", "_mbp", "-mbp", "viseme")):
        return "viseme"
    if any(k in s for k in ("hands", "palm", "nail")):
        return "hands"
    if "teeth" in s or "mouth-interior" in s or "mouth_interior" in s:
        return "teeth"
    if ("left_eye" in s or "lef_eye" in s or "right_eye" in s or "left-eye" in s or "right-eye" in s) and "closed" not in s:
        return "eyes"
    if s.startswith("04-") or any(k in s for k in ("smiling", "skeptical", "sketpical", "surprised", "concerned", "laughing", "annoyed", "eyes-closed")):
        if "neutral" in s:
            return "head-view"
        return "expression"
    if "body" in s or "jumpsuit" in s or s.startswith("02-0") or s.startswith("02-2"):
        return "body-view"
    if s.startswith("03-") or s.startswith("01-") or "head" in s:
        return "head-view"
    return "other"


def _find_input_image(ing_dir: pathlib.Path) -> pathlib.Path | None:
    for cand in ("image.png", "rgb.png", "input.png", "aligned.png", "photo.png", "source.png"):
        p = ing_dir / cand
        if p.exists():
            return p
    meta_p = ing_dir / "meta.json"
    if meta_p.exists():
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            for k in ("source_path", "image_path", "path", "input_path"):
                if k in m and m[k] and pathlib.Path(m[k]).exists():
                    return pathlib.Path(m[k])
        except Exception:
            pass
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for p in sorted(ing_dir.glob(ext)):
            if not any(t in p.name.lower() for t in ("mask", "silhouette", "alpha", "skin", "hair", "bg")):
                return p
    return None


def _diagnose_row(vclass: str, in_cams: bool, cam_kind: str, iou: float | None, ch: float | None,
                  lm: float | None, ref_fg: float | None, sil_fg: float | None, border_fg: float | None) -> str:
    if not in_cams:
        return f"not_in_cameras({vclass})"
    if vclass in ("hands", "eyes", "teeth", "viseme", "expression"):
        return f"WRONG_CLASS_IN_CAM({vclass}->{cam_kind})"
    if ref_fg is not None and (ref_fg > 0.78 or (border_fg is not None and border_fg > 0.35)):
        return f"BAD_REF_MASK(fg={ref_fg:.2f},brd={border_fg:.2f})"
    if ref_fg is not None and ref_fg < 0.03:
        return f"EMPTY_REF_MASK(fg={ref_fg:.3f})"
    if iou is None:
        return "no_iou"
    if iou >= 0.995 and (ch is None or ch <= 1.5) and (lm is None or lm <= 1.5):
        return "PASS"
    if vclass == "body-view":
        if sil_fg is not None and ref_fg is not None and abs(sil_fg - ref_fg) / max(ref_fg, 1e-3) > 0.25:
            return f"BODY_CAM_OR_CROP(ref_fg={ref_fg:.2f},sil_fg={sil_fg:.2f})"
        return "BODY_GEOM_OR_POSE"
    # head-view diagnostics
    if sil_fg is not None and ref_fg is not None:
        ratio = sil_fg / max(ref_fg, 1e-4)
        if ratio < 0.70 or ratio > 1.35:
            return f"CAM_SCALE_OR_MASK(sil/ref={ratio:.2f})"
    if lm is not None and lm > 12.0:
        return f"CAM_POSE_OR_LM(lm={lm:.1f}px)"
    if iou < 0.90:
        return "GEOM_OR_HAIR_SIL"
    return "FINE_GEOM_GAP"


def triage_subject(run, out_dir):
    """Per-image Tier A triage: full table (ingested + cameras), classification, diagnosis, and overlay PNGs."""
    run = pathlib.Path(run)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    V_all, F_all, _ = load_glb_zup(run / "04_hair/character_final.glb")
    dz = np.load(run / "02_face/face_fitted.npz")
    V_head, Fh = dz["verts"], dz["faces"]
    cams = json.load(open(run / "02_face/cameras.json"))
    lm = json.load(open(run / "01_base/landmark_map.json"))
    fi = np.array(lm["face_idx"]); bary = np.array(lm["bary"]); hit = np.array(lm["ray_hit"], bool)
    P3 = (V_head[Fh[fi]] * bary[..., None]).sum(1)

    ing_root = run / "00_ingest"
    all_names = sorted(set(list(cams.keys()) + [p.name for p in ing_root.iterdir() if p.is_dir()]))

    rows = []
    tiles = []
    for name in all_names:
        vclass = classify_view(name)
        in_cams = name in cams
        ing_dir = ing_root / name
        cam = cams.get(name)
        cam_kind = cam.get("kind", "?") if cam else "-"

        # Inspect ref mask even if not in cams
        mask_p = None
        if cam and cam.get("masks_dir"):
            mp = pathlib.Path(cam["masks_dir"]) / "head_silhouette.png"
            if mp.exists():
                mask_p = mp
        if mask_p is None:
            for cand in ("masks/head_silhouette.png", "head_silhouette.png", "mask.png"):
                mp = ing_dir / cand
                if mp.exists():
                    mask_p = mp
                    break

        ref = (cv2.imread(str(mask_p), 0) > 127) if mask_p is not None else None
        ref_fg = float(ref.mean()) if ref is not None else None
        border_fg = None
        if ref is not None:
            brd = np.concatenate([ref[0, :], ref[-1, :], ref[:, 0], ref[:, -1]])
            border_fg = float(brd.mean())

        iou_full = iou_body = ch_full = lm_px = sil_fg = dx_px = dy_px = None
        sil = None
        uv_proj = ref_lm = ok_lm = None

        if in_cams and ref is not None:
            K, R, t = np.array(cam["K"]), np.array(cam["R"]), np.array(cam["t"])
            W, H = int(cam["width"]), int(cam["height"])
            sil = M.silhouette(V_all, F_all, K, R, t, H, W)
            sil_h = M.silhouette(V_head, Fh, K, R, t, H, W)
            s = 2048.0 / max(W, H)
            sil2 = cv2.resize(sil.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
            silh2 = cv2.resize(sil_h.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
            ref2 = cv2.resize(ref.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
            iou_full = float(M.iou(sil2, ref2))
            iou_body = float(M.iou(silh2, ref2))
            ch_full = float(M.chamfer_px(sil2, ref2))
            sil_fg = float(sil2.mean())
            if sil2.any() and ref2.any():
                ys1, xs1 = np.nonzero(sil2); ys2, xs2 = np.nonzero(ref2)
                dx_px = float(xs1.mean() - xs2.mean())
                dy_px = float(ys1.mean() - ys2.mean())
            lp = cam.get("landmarks_path") or str(ing_dir / "landmarks.npy")
            if pathlib.Path(lp).exists():
                rl = np.load(lp)[:len(P3)]
                if len(rl) > 0:
                    if rl.max() <= 1.5:
                        rl = rl * [W, H]
                    uv, _ = M.project(P3, K, R, t)
                    ok = hit[:len(rl)]
                    if ok.any():
                        lm_px = float(M.landmark_err_px(uv[:len(rl)][ok], rl[ok]) * s)
                        uv_proj, ref_lm, ok_lm = uv[:len(rl)], rl, ok

        diag = _diagnose_row(vclass, in_cams, cam_kind, iou_full, ch_full, lm_px, ref_fg, sil_fg, border_fg)
        row = dict(
            name=name, vclass=vclass, in_cams=in_cams, cam_kind=cam_kind,
            iou=iou_full, iou_nohair=iou_body, chamfer_px=ch_full, landmark_px=lm_px,
            ref_fg=ref_fg, sil_fg=sil_fg, border_fg=border_fg, dx_px=dx_px, dy_px=dy_px,
            diagnosis=diag,
        )
        rows.append(row)

        # Render overlay PNG for every camera view (and key un-camera'd head/body views!)
        if in_cams:
            img_p = pathlib.Path(cam["image_path"]) if (cam and cam.get("image_path") and pathlib.Path(cam["image_path"]).exists()) else _find_input_image(ing_dir)
            if img_p is not None:
                im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            else:
                H_i, W_i = (ref.shape[:2] if ref is not None else (512, 512))
                im = np.full((H_i, W_i, 3), 40, np.uint8)
            if ref is not None and im.shape[:2] != ref.shape[:2]:
                im = cv2.resize(im, (ref.shape[1], ref.shape[0]))
            ov = im.copy()
            if ref is not None:
                # Tint ref mask lightly green, draw bright green contour
                ov[ref] = (ov[ref].astype(np.float32) * 0.80 + np.array([0, 200, 0]) * 0.20).astype(np.uint8)
                cs_r, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cs_r, -1, (0, 255, 0), 3)
            if sil is not None:
                ov[sil] = (ov[sil].astype(np.float32) * 0.80 + np.array([0, 0, 220]) * 0.20).astype(np.uint8)
                cs_s, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cs_s, -1, (0, 60, 255), 3)
            if uv_proj is not None and ref_lm is not None and ok_lm is not None:
                for p_est, p_ref in zip(uv_proj[ok_lm][::4], ref_lm[ok_lm][::4]):
                    pe = (int(round(p_est[0])), int(round(p_est[1])))
                    pr = (int(round(p_ref[0])), int(round(p_ref[1])))
                    cv2.line(ov, pr, pe, (255, 255, 0), 1)
                    cv2.circle(ov, pr, 2, (0, 255, 255), -1)
                    cv2.circle(ov, pe, 2, (255, 0, 255), -1)
            # Resize to max 768 for compact overlays + contact sheet
            sc_o = min(768.0 / max(ov.shape[:2]), 1.0)
            ov_s = cv2.resize(ov, (int(round(ov.shape[1] * sc_o)), int(round(ov.shape[0] * sc_o))))
            bar = np.zeros((54, ov_s.shape[1], 3), np.uint8)
            iou_s = f"{iou_full:.3f}" if iou_full is not None else "n/a"
            ch_s = f"{ch_full:.1f}px" if ch_full is not None else "n/a"
            lm_s = f"{lm_px:.1f}px" if lm_px is not None else "n/a"
            cv2.putText(bar, f"{name[:36]} [{vclass} | cam={cam_kind}]", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bar, f"IoU={iou_s} ch={ch_s} lm={lm_s} | {diag}", (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 180), 1, cv2.LINE_AA)
            vis = np.vstack([bar, ov_s])
            cv2.imwrite(str(out_dir / f"{name}.png"), vis)
            # Make uniform 480x480 tile for contact sheet
            tw, th = 480, 480
            scale_t = min(tw / vis.shape[1], th / vis.shape[0])
            rz = cv2.resize(vis, (int(round(vis.shape[1] * scale_t)), int(round(vis.shape[0] * scale_t))))
            tile = np.zeros((th, tw, 3), np.uint8)
            tile[:rz.shape[0], :rz.shape[1]] = rz
            tiles.append(tile)

    if tiles:
        cols = min(4, len(tiles))
        nrows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((nrows * 480, cols * 480, 3), np.uint8)
        for idx, t_im in enumerate(tiles):
            r_i, c_i = divmod(idx, cols)
            sheet[r_i * 480 : (r_i + 1) * 480, c_i * 480 : (c_i + 1) * 480] = t_im
        cv2.imwrite(str(out_dir.parent / f"{run.name}_sheet.png"), sheet)

    (out_dir / "triage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--triage":
        out_root = pathlib.Path(sys.argv[2])
        for run_arg in sys.argv[3:]:
            rp = pathlib.Path(run_arg)
            rows = triage_subject(rp, out_root / rp.name)
            print(f"\n=== TRIAGE: {rp.name} (total={len(rows)}, in_cams={sum(r['in_cams'] for r in rows)}) ===")
            print(f"  {'name':42s} {'class':10s} {'cam_kind':14s} {'IoU':>6s} {'noHr':>6s} {'ch_px':>6s} {'lm_px':>6s} {'refFG':>5s} {'silFG':>5s} {'dx':>5s} {'dy':>5s} | diagnosis")
            for r in rows:
                f_ = lambda v, fmt: (fmt % v) if v is not None else "  -  "
                print(
                    f"  {r['name'][:42]:42s} {r['vclass']:10s} {r['cam_kind'][:14]:14s} "
                    f"{f_(r['iou'], '%6.3f')} {f_(r['iou_nohair'], '%6.3f')} {f_(r['chamfer_px'], '%6.1f')} {f_(r['landmark_px'], '%6.1f')} "
                    f"{f_(r['ref_fg'], '%5.2f')} {f_(r['sil_fg'], '%5.2f')} {f_(r['dx_px'], '%+5.0f')} {f_(r['dy_px'], '%+5.0f')} | {r['diagnosis']}"
                )
    else:
        for k, v in tier_a(sys.argv[1]).items(): print(k, {a: round(b, 4) for a, b in v.items()})
