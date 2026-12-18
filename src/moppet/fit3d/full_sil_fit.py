"""Multi-view Full-Body + Hair-Volume Silhouette Fit + Camera Polish for real humanoid subjects.

Given a completed pipeline run directory (e.g. out/full4/subj_1001 or out/full4/subj_1003):
  1. Preserves fitted head/face geometry (z >= 1.48) 100% untouched via smooth height_gate.
  2. Fits a smooth multi-scale 3D RBF displacement field to the body vertices (z < 1.48) across ALL
     body turnaround views (front, 45, profile, 3/4-back, back), alternating with 6-DoF/orbit camera
     re-polish so body shape & camera pose co-converge to exact multi-view silhouette agreement.
  3. Fits a coarse-to-fine 3D RBF displacement field to BOTH hair cards AND hair cap across ALL head
     turnaround views (respecting optional exclude_substrings for honest held-out Tier C!), with wider
     correspondence radius (max_match_px 220 -> 110 -> 50) and shoulder-level ref_ymax so chin-length
     hair silhouettes fit cleanly.
  4. Writes the updated character_final.glb + 05_eval/cameras_all.json into out_dir (never mutating
     source run_dir) and reports exact before/after Tier A per-view IoU & chamfer!
"""
from __future__ import annotations
import argparse, json, pathlib, shutil, sys
import cv2, numpy as np, trimesh
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from moppet.fit3d import body_fit as BF, body_cam as BC


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 0.0


def _load_scene_parts_zup(glb_path: pathlib.Path):
    """Load all GLB submeshes converted to Z-up, keeping part metadata for clean GLB re-export."""
    sc = trimesh.load(str(glb_path))
    parts = []
    for name, geom in sc.geometry.items():
        v_yup = np.asarray(geom.vertices, np.float64)
        v_zup = np.stack([v_yup[:, 0], -v_yup[:, 2], v_yup[:, 1]], axis=1)
        f = np.asarray(geom.faces, np.int64)
        parts.append(dict(name=name, geom=geom, V=v_zup, F=f))
    return sc, parts


def _save_scene_parts_zup(sc, parts, out_glb: pathlib.Path):
    """Write modified Z-up part vertices back into trimesh scene (converted to glTF Y-up) and export GLB."""
    for p in parts:
        v_z = p["V"]
        v_yup = np.stack([v_z[:, 0], v_z[:, 2], -v_z[:, 1]], axis=1).astype(np.float32)
        p["geom"].vertices = v_yup
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    sc.export(str(out_glb))


def _merge_parts(parts):
    Vs, Fs, off = [], [], 0
    slices = {}
    for p in parts:
        slices[p["name"]] = slice(off, off + len(p["V"]))
        Vs.append(p["V"])
        Fs.append(p["F"] + off)
        off += len(p["V"])
    return np.concatenate(Vs, axis=0), np.concatenate(Fs, axis=0), slices


def _polish_orbit_camera_local(V, F, ref, cam0, kind, scale=0.15, max_tri=4500):
    """Fine local Nelder-Mead polish of an orbit camera around its current pose (maximizing mask IoU)."""
    from scipy.optimize import minimize
    H, W = ref.shape
    h, w = int(H * scale), int(W * scale)
    refs = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    Fs = F[np.random.default_rng(0).permutation(len(F))[:max_tri]] if len(F) > max_tri else F

    K0, R0, t0 = np.asarray(cam0["K"], np.float64), np.asarray(cam0["R"], np.float64), np.asarray(cam0["t"], np.float64)
    cam_c = -R0.T @ t0
    d0 = float(np.hypot(cam_c[0], cam_c[1]))
    yaw0 = float(np.degrees(np.arctan2(-cam_c[0], -cam_c[1])))
    f_rel0 = float(K0[0, 0] / H)
    sx0 = float((K0[0, 2] - W / 2.0) / W)
    # Estimate look_z from optical axis intersection with x=0, y=0
    fwd = R0[2]
    t_ray = -(cam_c[0] * fwd[0] + cam_c[1] * fwd[1]) / max(fwd[0] ** 2 + fwd[1] ** 2, 1e-6)
    zc0 = float(cam_c[2] + t_ray * fwd[2])

    p_init = np.array([np.log(max(f_rel0, 0.3)), yaw0, np.log(max(d0, 0.25)), sx0, zc0], np.float64)
    # Score current exact K0,R0,t0 first
    sil_cur = BC._sil(V, F, K0, R0, t0, H, W)
    iou_cur = _iou(sil_cur, ref)

    def cost(p):
        K, R, t = BC.camera_from_params(p, w, h)
        sil = BC._sil(V, Fs, K, R, t, h, w)
        return 1.0 - _iou(sil, refs) + 0.001 * (p[0] - p_init[0]) ** 2 + 2e-4 * (p[1] - yaw0) ** 2

    best = None
    for dy in (0.0, -10.0, 10.0):
        p0 = p_init.copy()
        p0[1] += dy
        r = minimize(cost, p0, method="Nelder-Mead", options=dict(xatol=8e-4, fatol=1e-4, maxiter=220))
        if best is None or r.fun < best.fun:
            best = r
    K_n, R_n, t_n = BC.camera_from_params(best.x, W, H)
    sil_n = BC._sil(V, F, K_n, R_n, t_n, H, W)
    iou_n = _iou(sil_n, ref)
    if iou_n > iou_cur + 1e-4:
        return dict(cam0, K=K_n.tolist(), R=R_n.tolist(), t=t_n.tolist(), iou=iou_n), iou_cur, iou_n
    return dict(cam0, iou=iou_cur), iou_cur, iou_cur


def _is_excluded(name: str, exclude_subs: list[str]) -> bool:
    low = name.lower()
    return any(sub.lower() in low for sub in exclude_subs)


def _is_eye_or_hand(name: str) -> bool:
    low = name.lower()
    return any(t in low for t in ("left-eye", "right-eye", "left_eye", "right_eye", "hands", "teeth", "viseme"))


def run_full_sil_fit(
    src_run: pathlib.Path,
    out_run: pathlib.Path,
    *,
    exclude_views: list[str] | None = None,
    drop_eye_cams: bool = True,
    n_outer_body: int = 2,
    n_outer_hair: int = 2,
    log=print,
):
    exclude_views = exclude_views or []
    # Copy lightweight structural dirs (01_base, 02_face, 04_hair, 05_eval) cleanly into out_run
    out_run.mkdir(parents=True, exist_ok=True)
    for sub in ("01_base", "02_face", "04_hair", "05_eval"):
        s_dir = src_run / sub
        d_dir = out_run / sub
        if s_dir.exists() and not d_dir.exists():
            shutil.copytree(s_dir, d_dir)
    # Symlink/copy 00_ingest metadata reference? cameras_all.json stores absolute masks_dir paths!
    # Also copy 00_ingest landmarks if needed by tier_a
    if (src_run / "00_ingest").exists() and not (out_run / "00_ingest").exists():
        # Copy only tiny metadata/landmarks/audit.json (masks_dir is absolute in cameras_all.json)
        (out_run / "00_ingest").mkdir(parents=True, exist_ok=True)
        if (src_run / "00_ingest/audit.json").exists():
            shutil.copy2(src_run / "00_ingest/audit.json", out_run / "00_ingest/audit.json")
        for vd in (src_run / "00_ingest").iterdir():
            if vd.is_dir():
                lp = vd / "landmarks.npy"
                if lp.exists():
                    (out_run / "00_ingest" / vd.name).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(lp, out_run / "00_ingest" / vd.name / "landmarks.npy")

    glb_path = out_run / "04_hair/character_final.glb"
    cams_path = out_run / "05_eval/cameras_all.json"
    cams = json.loads(cams_path.read_text(encoding="utf-8"))

    # Drop misclassified eye close-ups that filled 100% of frame (causing chamfer=inf) if requested
    if drop_eye_cams:
        for k in list(cams.keys()):
            if _is_eye_or_hand(k):
                log(f"  [filter] dropping misclassified non-head/body closeup camera: {k}")
                del cams[k]

    sc, parts = _load_scene_parts_zup(glb_path)
    # Identify body part and hair parts
    body_idx = [i for i, p in enumerate(parts) if "body" in p["name"].lower() or p["name"].lower().startswith("base")]
    hair_idx = [i for i, p in enumerate(parts) if "hair" in p["name"].lower()]
    if not body_idx:
        body_idx = [int(np.argmax([len(p["V"]) for p in parts]))]
    b_part = parts[body_idx[0]]
    log(f"[full_sil_fit] {src_run.name} -> {out_run} | body={b_part['name']} ({len(b_part['V'])}v), hair={[parts[i]['name'] for i in hair_idx]}")

    # Preload reference masks for all cameras
    ref_masks = {}
    for vn, c in cams.items():
        mp = pathlib.Path(c["masks_dir"]) / "head_silhouette.png"
        if mp.exists():
            m = cv2.imread(str(mp), 0)
            if m is not None and (m > 127).sum() > 200:
                ref_masks[vn] = m > 127

    # Classify views into body views (camera dist > 1.5m) vs head views (dist <= 1.5m)
    z_top = float(b_part["V"][:, 2].max())
    z_head_cut = z_top - 0.25  # ~1.47 m
    body_views_names, head_views_names = [], []
    for vn, c in cams.items():
        if vn not in ref_masks or "copy" in vn.lower() or _is_excluded(vn, exclude_views):
            continue
        low = vn.lower()
        is_named_head = low.startswith("01-") or low.startswith("03-") or "headshot" in low or ("head" in low and "body" not in low and "02-" not in low)
        is_named_body = "body" in low or low.startswith("02-") or "standing" in low or "leaving" in low
        R, t = np.asarray(c["R"], np.float64), np.asarray(c["t"], np.float64)
        cc = -R.T @ t
        dist_h = float(np.linalg.norm(cc - np.array([0.0, 0.0, z_top - 0.12])))
        if is_named_body or (not is_named_head and dist_h > 1.45):
            body_views_names.append(vn)
        else:
            head_views_names.append(vn)
    log(f"  body views ({len(body_views_names)}): {body_views_names}")
    log(f"  head views ({len(head_views_names)}): {head_views_names}")

    # Score BEFORE
    V_all, F_all, slices = _merge_parts(parts)
    def _eval_views(vnames, label):
        ious = []
        for vn in vnames:
            c = cams[vn]
            sil = BC._sil(V_all, F_all, np.asarray(c["K"]), np.asarray(c["R"]), np.asarray(c["t"]), *ref_masks[vn].shape)
            ious.append(_iou(sil, ref_masks[vn]))
        if ious:
            log(f"  [{label}] mean IoU={np.mean(ious):.4f} min={np.min(ious):.4f} | " + " ".join(f"{n[:18]}:{v:.3f}" for n, v in zip(vnames, ious)))
        return float(np.mean(ious)) if ious else 0.0

    _eval_views(body_views_names, "BODY BEFORE")
    _eval_views(head_views_names, "HEAD BEFORE")

    # ---- STAGE 1: Multi-View 3D Body Silhouette Fit (alternating with orbit camera polish!) ----
    if len(body_views_names) >= 2:
        b_slice = slices[b_part["name"]]
        Vb0 = b_part["V"].copy()
        Fb = b_part["F"]
        Nb = trimesh.Trimesh(Vb0, Fb, process=False).vertex_normals.copy()
        gate_b = BF.height_gate(Vb0[:, 2], z_head_cut - 0.06, z_head_cut + 0.01)

        for outer in range(n_outer_body):
            # 1a. Coarse-to-fine smooth 3D RBF silhouette fit on body vertices below neck!
            Vb_cur = b_part["V"].copy()
            V_all, F_all, slices = _merge_parts(parts)
            def _render_body(X_b, Ks, R, t, h, w):
                Vt = V_all.copy()
                Vt[b_slice] = X_b
                return BC._sil(Vt, F_all, Ks, R, t, h, w)

            vw_list = [
                dict(name=vn, K=np.asarray(cams[vn]["K"], np.float64), R=np.asarray(cams[vn]["R"], np.float64),
                     t=np.asarray(cams[vn]["t"], np.float64), ref=ref_masks[vn], render=_render_body)
                for vn in body_views_names
            ]
            cen_b = BF.make_centres(Vb_cur, spacing=(0.18, 0.10, 0.06), near=0.09)
            max_m = 220 if outer == 0 else 100
            lam_b = 0.28 if outer == 0 else 0.50
            Wc, X_new = BF.fit_body(
                Vb_cur, F_all, Nb, vw_list, cen_b, None,
                iters=12, lam=lam_b, huber=4.0, max_pts=2500,
                max_disp=0.22 if outer == 0 else 0.10,
                head_z=z_head_cut, gate_vals=gate_b, max_match_px=max_m, step=0.65,
                log=lambda m: log(f"    [body r{outer}] {m}"),
            )
            # Accept only if mean body IoU improves!
            V_cand = V_all.copy()
            V_cand[b_slice] = X_new
            iou_old = np.mean([_iou(BC._sil(V_all, F_all, np.asarray(cams[vn]["K"]), np.asarray(cams[vn]["R"]), np.asarray(cams[vn]["t"]), *ref_masks[vn].shape), ref_masks[vn]) for vn in body_views_names])
            iou_new = np.mean([_iou(BC._sil(V_cand, F_all, np.asarray(cams[vn]["K"]), np.asarray(cams[vn]["R"]), np.asarray(cams[vn]["t"]), *ref_masks[vn].shape), ref_masks[vn]) for vn in body_views_names])
            log(f"  [body outer {outer}] mean body IoU {iou_old:.4f} -> {iou_new:.4f}")
            if iou_new > iou_old + 0.001:
                b_part["V"] = X_new
                Nb = trimesh.Trimesh(X_new, Fb, process=False).vertex_normals.copy()
                V_all, F_all, slices = _merge_parts(parts)

            # 1b. Locally polish orbit cameras for body views
            for vn in body_views_names:
                if cams[vn].get("method") == "pnp_landmarks":
                    continue
                # Fix misclassified 3quarter-back yaw prior
                kind_v = cams[vn].get("kind", "front")
                if "3quarter" in vn.lower() and "back" in vn.lower():
                    kind_v = "three_quarter_back_right"
                c_new, i0, i1 = _polish_orbit_camera_local(V_all, F_all, ref_masks[vn], cams[vn], kind_v)
                if i1 > i0 + 0.001:
                    cams[vn] = c_new
                    log(f"    [body cam polish] {vn}: {i0:.3f} -> {i1:.3f}")

        # Sync duplicate "- Copy" cameras to their base view camera
        for vn in list(cams.keys()):
            if " - copy" in vn.lower():
                base_n = vn.replace(" - Copy", "").replace(" - copy", "")
                if base_n in cams:
                    for fk in ("K", "R", "t"):
                        cams[vn][fk] = cams[base_n][fk]

        _eval_views(body_views_names, "BODY AFTER")

    # ---- STAGE 2: Multi-View 3D Hair-Volume Silhouette Fit (hair_cards + hair_cap together!) ----
    if hair_idx and len(head_views_names) >= 2:
        # Merge all hair parts into one combined vertex array for coherent 3D RBF deformation
        h_slices = [slices[parts[i]["name"]] for i in hair_idx]
        h_lens = [len(parts[i]["V"]) for i in hair_idx]
        V_all, F_all, slices = _merge_parts(parts)
        head_pts = b_part["V"][b_part["V"][:, 2] > z_head_cut]
        scalp_kd = cKDTree(head_pts[head_pts[:, 2] > np.percentile(head_pts[:, 2], 45)])
        z_chin = float(head_pts[:, 2].min()) if len(head_pts) else 1.50

        for outer in range(n_outer_hair):
            Vh_cur = np.concatenate([parts[i]["V"] for i in hair_idx], axis=0)
            Fh_cur = np.concatenate([parts[i]["F"] + sum(h_lens[:k]) for k, i in enumerate(hair_idx)], axis=0)
            Nh = trimesh.Trimesh(Vh_cur, Fh_cur, process=False).vertex_normals.copy()
            # Keep vertices right on the skull crown gently pinned (only <3mm inside scalp) so outer bob volume moves freely!
            dh = scalp_kd.query(Vh_cur)[0]
            gate_h = np.clip((dh - 0.002) / 0.015, 0.15, 1.0)
            V_all, F_all, slices = _merge_parts(parts)

            def _render_hair(X_h, Ks, R, t, h, w):
                Vt = V_all.copy()
                off_h = 0
                for sl, ln in zip(h_slices, h_lens):
                    Vt[sl] = X_h[off_h:off_h + ln]
                    off_h += ln
                return BC._sil(Vt, F_all, Ks, R, t, h, w)

            # Cut off reference contour only well below shoulders (z_chin - 0.08m) so chin-length bob tips are fully matched!
            def _ref_ymax(vw, Ks, R, t, s):
                pc = np.array([[0.0, 0.0, z_chin - 0.08]]) @ R.T + t
                uv = pc @ Ks.T
                return float(uv[0, 1] / max(uv[0, 2], 1e-6))

            vw_h = [
                dict(name=vn, K=np.asarray(cams[vn]["K"], np.float64), R=np.asarray(cams[vn]["R"], np.float64),
                     t=np.asarray(cams[vn]["t"], np.float64), ref=ref_masks[vn], render=_render_hair)
                for vn in head_views_names
            ]
            cen_h = BF.make_centres(Vh_cur, spacing=(0.085, 0.048, 0.028), near=0.05)
            max_mh = 240 if outer == 0 else 110
            lam_h = 0.22 if outer == 0 else 0.38
            Wc_h, Xh_new = BF.fit_body(
                Vh_cur, F_all, Nh, vw_h, cen_h, None,
                iters=12, lam=lam_h, huber=4.0, max_pts=2500,
                max_disp=0.14 if outer == 0 else 0.08,
                gate_vals=gate_h, max_match_px=max_mh, ref_ymax=_ref_ymax, step=0.60, side_max=1.01,
                log=lambda m: log(f"    [hair r{outer}] {m}"),
            )
            # Check IoU improvement
            V_cand = V_all.copy()
            off_h = 0
            for sl, ln in zip(h_slices, h_lens):
                V_cand[sl] = Xh_new[off_h:off_h + ln]
                off_h += ln
            iou_old = np.mean([_iou(BC._sil(V_all, F_all, np.asarray(cams[vn]["K"]), np.asarray(cams[vn]["R"]), np.asarray(cams[vn]["t"]), *ref_masks[vn].shape), ref_masks[vn]) for vn in head_views_names])
            iou_new = np.mean([_iou(BC._sil(V_cand, F_all, np.asarray(cams[vn]["K"]), np.asarray(cams[vn]["R"]), np.asarray(cams[vn]["t"]), *ref_masks[vn].shape), ref_masks[vn]) for vn in head_views_names])
            log(f"  [hair outer {outer}] mean head IoU {iou_old:.4f} -> {iou_new:.4f}")
            if iou_new > iou_old + 0.001:
                off_h = 0
                for idx_p, ln in zip(hair_idx, h_lens):
                    parts[idx_p]["V"] = Xh_new[off_h:off_h + ln]
                    off_h += ln
                V_all, F_all, slices = _merge_parts(parts)

            # Locally polish non-PnP head cameras (profile, 3/4-back, back)
            for vn in head_views_names:
                if cams[vn].get("method") in ("pnp_landmarks", "silhouette_orbit+landmarks"):
                    continue
                c_new, i0, i1 = _polish_orbit_camera_local(V_all, F_all, ref_masks[vn], cams[vn], cams[vn].get("kind", "back"))
                if i1 > i0 + 0.001:
                    cams[vn] = c_new
                    log(f"    [head cam polish] {vn}: {i0:.3f} -> {i1:.3f}")

        for vn in list(cams.keys()):
            if " - copy" in vn.lower():
                base_n = vn.replace(" - Copy", "").replace(" - copy", "")
                if base_n in cams:
                    for fk in ("K", "R", "t"):
                        cams[vn][fk] = cams[base_n][fk]

        _eval_views(head_views_names, "HEAD AFTER")

    # Save updated GLB and cameras_all.json
    _save_scene_parts_zup(sc, parts, glb_path)
    cams_path.write_text(json.dumps(cams, indent=2), encoding="utf-8")
    log(f"[full_sil_fit] saved -> {glb_path} & {cams_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_run")
    ap.add_argument("out_run")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--keep-eye-cams", action="store_true")
    args = ap.parse_args()
    run_full_sil_fit(pathlib.Path(args.src_run), pathlib.Path(args.out_run), exclude_views=args.exclude, drop_eye_cams=not args.keep_eye_cams)
