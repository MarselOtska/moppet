"""Geometry-guided refinement of ingest skin/hair masks for head turnaround views.

Why: Heuristic ingest segmentation frequently mislabels ears, upper forehead, neck sides, and
under-jaw beard/shadow as hair (preventing Stage 3 projection there), while leaving stray forehead
and temple hair wisps inside `skin.png` (baking dark strands onto the bald forehead).

How (non-mutating — `00_ingest/` masks are read-only and refined copies are written under `out_masks_root`):
  1. Fits 3D Lab Gaussians for confident face skin and confident crown scalp hair from the primary
     front turnaround view -> per-pixel log-likelihood ratio (`llr`).
  2. Projects the fitted bald mesh (`face_fitted.npz`) through each calibrated head view's camera to
     obtain dense per-pixel 3D surface coordinates `(x, y, z)`.
  3. Detects whether the subject has hanging scalp hair below ear level (`has_hanging_hair`) by
     checking for off-mesh foreground hair below `z_eye - 0.015`:
       - Short-haired / bearded subjects (`has_hanging_hair == False`): reclaims facial beard/stubble
         in front of the ear below `z_side_hair = z_side + 0.011` (accounting for Stage 3's 23 px
         secondary-view hair dilation) and front-neck shadow.
       - Long / bob-haired subjects (`has_hanging_hair == True`): preserves hanging `hair0` curtains
         over the jaw/neck so hanging hair is never baked onto skin.
  4. Strips forehead/temple hair wisps and a narrow hairline root-shadow band above the brows, while
     preserving clean skin, ears, and beard.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from moppet.schema import IngestAudit
from moppet.stages.diff_raster import rasterize_zbuffer_np


def _read_heuristic_mask_with_sha(mdir: Path, name: str) -> tuple[np.ndarray | None, str | None, str | None]:
    """Read original heuristic mask without writing to `mdir`.

    If a legacy `*.heuristic.png` backup already exists in `mdir`, reads that pristine backup;
    otherwise reads `mdir / name` directly. Returns `(mask_bool, sha256_hex_or_none, source_filename)`.
    """
    bak = mdir / name.replace(".png", ".heuristic.png")
    src = mdir / name
    target = bak if bak.exists() else (src if src.exists() else None)
    if target is None:
        return None, None, None
    raw_bytes = target.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return ((img > 127) if img is not None else None), sha, target.name


def _read_heuristic_mask(mdir: Path, name: str) -> np.ndarray | None:
    """Read original heuristic mask read-only (prefers legacy `*.heuristic.png` if present)."""
    mask, _, _ = _read_heuristic_mask_with_sha(mdir, name)
    return mask


def resolve_refined_or_ingest_masks_dir(
    view_name: str,
    ingest_masks_dir: str | Path | None,
    skin_out_dir: str | Path | None,
) -> Path | None:
    """Resolve a view's mask directory, preferring `skin_out_dir/refined_masks/<view>/masks` over ingest."""
    if skin_out_dir is not None:
        cand = Path(skin_out_dir) / "refined_masks" / view_name / "masks"
        if cand.is_dir():
            return cand
    if ingest_masks_dir is not None:
        return Path(ingest_masks_dir)
    return None


def _fit_lab_gaussian(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    if len(samples) < 30:
        return None
    x = samples.astype(np.float64)
    mu = x.mean(axis=0)
    cov = np.cov(x.T) + np.eye(3, dtype=np.float64) * 4.0
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return None
    return mu, np.linalg.inv(cov), float(logdet)


def _eval_lab_loglik(lab: np.ndarray, g: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu, icov, ld = g
    dlt = lab.reshape(-1, 3).astype(np.float64) - mu[None, :]
    ll = -0.5 * np.einsum("ij,jk,ik->i", dlt, icov, dlt) - 0.5 * ld
    return ll.reshape(lab.shape[:2]).astype(np.float32)


def _is_non_head_view(name: str) -> bool:
    lo = name.lower()
    return lo.startswith(("02-", "04-", "05-", "06-")) or any(
        t in lo for t in ("body", "standing", "leaving", " - copy", "eye", "iris", "hand", "palm", "nail", "teeth")
    )


def refine_single_view_masks(
    bgr: np.ndarray,
    skin0: np.ndarray,
    hair0: np.ndarray,
    shirt0: np.ndarray | None,
    fg0: np.ndarray,
    *,
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    G_skin: tuple[np.ndarray, np.ndarray, float],
    G_hair: tuple[np.ndarray, np.ndarray, float],
    z_hairline: float,
    z_brow: float,
    z_eye: float,
    z_side_hair: float,
    z_chin: float,
    y_tragus: float,
    y_temple: float,
    y_earfront: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Refine `(skin, hair)` boolean masks for a single calibrated head view."""
    H, W = bgr.shape[:2]
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

    shirt_b = shirt0 if shirt0 is not None else np.zeros((H, W), dtype=bool)
    fidx, bary, _ = rasterize_zbuffer_np(verts, faces, K, R, t, H, W)
    hit = fidx >= 0
    if int(hit.sum()) < 200:
        return skin0.copy(), hair0.copy(), {"skipped": True, "reason": "no_mesh_hits"}

    P = np.zeros((H, W, 3), dtype=np.float64)
    P[hit] = (verts[faces[fidx[hit]]] * bary[hit][:, :, None]).sum(axis=1)

    scale_px = max(float(max(H, W)) / 1024.0, 0.5)
    k_near = max(15, round(61 * scale_px) | 1)
    near_mesh = cv2.dilate(hit.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_near, k_near))) > 0

    # Nearest-hit surface height/depth map extending smoothly outside the mesh silhouette
    _, lbl = cv2.distanceTransformWithLabels((~hit).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    hy, hx = np.nonzero(hit)
    idx_of = np.zeros(int(lbl.max()) + 1, dtype=np.int64)
    idx_of[lbl[hy, hx]] = np.arange(len(hy), dtype=np.int64)
    zmap = P[hy, hx, 2][idx_of[lbl]]
    ymap = P[hy, hx, 1][idx_of[lbl]]

    llr = cv2.GaussianBlur(_eval_lab_loglik(lab, G_skin) - _eval_lab_loglik(lab, G_hair), (0, 0), 1.5)
    skin_col = llr > 1.0
    hair_col = llr < -3.0
    # R02 fix: Shirt mask is ONLY valid below the lower neck/clavicle line (z_chin - 0.058m) — NEVER erase under-chin throat!
    shirt_valid = shirt_b & (zmap < z_chin - 0.056)
    not_shirt = ~(cv2.dilate(shirt_valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    below_hairline = zmap < z_hairline

    # R02 fix: Detect hanging scalp hair curtain strictly anterior/lateral to ear & cheek (NOT short back-of-neck hair in profile!)
    low_offmesh_hair = (~hit) & fg0 & hair0 & (zmap < z_eye - 0.015) & (zmap > z_chin - 0.05) & (ymap < y_tragus + 0.025)
    low_mesh_band = hit & (P[..., 2] < z_eye - 0.015) & (P[..., 2] > z_chin - 0.05) & (P[..., 1] < y_tragus + 0.025)
    hanging_ratio = float(low_offmesh_hair.sum()) / max(float(low_mesh_band.sum()), 100.0)
    has_hanging_hair = hanging_ratio > 0.22

    # Expand beard_zone cleanly back to ear front (y_earfront + 0.008) & down onto upper neck so sideburns & throat blend smoothly!
    beard_zone = hit & (P[..., 2] < z_side_hair + 0.006) & (P[..., 1] < y_earfront + 0.010) & (P[..., 2] > z_chin - 0.036)
    neck_front = (zmap <= z_chin + 0.004) & (zmap > z_chin - 0.075) & (ymap < y_tragus + 0.032)

    if has_hanging_hair:
        # Preserve hanging scalp hair over jaw/neck; recover only clearly skin-colored exposed skin/ears
        cand = (skin0 | skin_col | (beard_zone & ~hair0) | (neck_front & ~hair0)) & fg0 & not_shirt & near_mesh & below_hairline
    else:
        # Short-haired / bearded subject: dark beard/stubble and under-jaw shadow are skin, not scalp hair
        cand = (
            (skin0 | skin_col | (beard_zone & ~hair0) | (beard_zone & (llr > -6.0)) | neck_front)
            & fg0
            & not_shirt
            & near_mesh
            & below_hairline
        )

    # Forehead & temple hair wisps
    temple = (P[..., 2] > z_side_hair) & (P[..., 1] > y_temple)
    forehead = hit & ((P[..., 2] > z_brow) | temple)
    near_hair0 = cv2.dilate(hair0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_near, k_near))) > 0

    skin_chroma = float(np.hypot(G_skin[0][1], G_skin[0][2]))
    hair_chroma = float(np.hypot(G_hair[0][1], G_hair[0][2]))
    if skin_chroma >= 12.0 and hair_chroma <= skin_chroma * 1.15:
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        grey = (
            cv2.GaussianBlur((chroma < 0.55 * skin_chroma).astype(np.float32), (0, 0), 1.5) > 0.5
        ) & near_hair0
    else:
        grey = np.zeros((H, W), dtype=bool)

    wisps = forehead & (hair_col | (near_hair0 & (llr < 0.0)) | grey)
    wisps = cv2.dilate(wisps.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cand &= ~wisps

    m = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m[wisps] = 0

    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n_cc, dtype=bool)
    if np.any(skin0 & (m > 0)):
        touch = np.unique(cc[skin0 & (m > 0)])
        keep[touch] = True
    keep |= st[:, cv2.CC_STAT_AREA] > 0.004 * H * W
    keep[0] = False
    skin1 = keep[cc]

    _n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats((~skin1).astype(np.uint8), connectivity=4)
    small = st_h[:, cv2.CC_STAT_AREA] < 60
    small[0] = False
    skin1 |= small[cc_h] & (~wisps)

    hair1 = (hair0 | wisps) & (~skin1)

    # Hairline root-shadow band above brows/temples (~9 mm under the hair edge)
    k_band = max(11, round(41 * scale_px) | 1)
    band = (
        (cv2.dilate(hair1.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_band, k_band))) > 0)
        & fg0
        & ((zmap > z_brow) | ((zmap > z_side_hair) & (ymap > y_temple)))
    )
    if not has_hanging_hair:
        hair1 &= ~beard_zone
        hair1 &= ~neck_front
    hair1 |= band
    skin1 &= ~band
    # Also write sanitized shirt mask back if false throat-shirt pixels were cleaned!
    stats = {
        "skipped": False,
        "has_hanging_hair": bool(has_hanging_hair),
        "hanging_ratio": round(hanging_ratio, 3),
        "shirt_cleaned_px": int((shirt_b & ~shirt_valid).sum()),
        "skin_px_before": int(skin0.sum()),
        "skin_px_after": int(skin1.sum()),
        "skin_added_px": int((skin1 & ~skin0).sum()),
        "skin_removed_px": int((skin0 & ~skin1).sum()),
        "hair_px_before": int(hair0.sum()),
        "hair_px_after": int(hair1.sum()),
        "forehead_wisps_px": int(wisps.sum()),
    }
    return skin1, hair1, stats


def refine_head_masks_with_geometry(
    audit: IngestAudit,
    cameras: dict[str, dict[str, Any]],
    verts: np.ndarray,
    faces: np.ndarray,
    head_weight_pipeline: np.ndarray,
    landmark_map: dict[str, Any] | None,
    *,
    diag_out_path: str | Path | None = None,
    out_masks_root: str | Path | None = None,
    mutate_ingest_in_place: bool = False,
) -> dict[str, Any]:
    """Refine `skin.png`, `hair.png`, and `shirt.png` for all calibrated head turnaround views using 3D geometry.

    Reads `00_ingest/` masks strictly read-only by default and writes refined outputs under
    `Path(out_masks_root) / cname / "masks"`. Never mutates `00_ingest/` unless
    `mutate_ingest_in_place=True` is explicitly requested.
    """
    if landmark_map is None or len(landmark_map.get("face_idx", [])) < 460:
        return {"skipped": True, "reason": "missing_landmark_map"}

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    hwp = np.asarray(head_weight_pipeline, dtype=np.float64)

    lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
    lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
    L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)

    x_mid = float(0.5 * (L3[33, 0] + L3[263, 0]))
    z_hairline = float(L3[10, 2]) + 0.025
    z_eye = float(0.5 * (L3[33, 2] + L3[263, 2]))
    z_brow = float(max(L3[105, 2], L3[334, 2])) + 0.006
    z_chin = float(L3[152, 2])
    y_tragus = float(0.5 * (L3[234, 1] + L3[454, 1]))
    z_side = z_eye - 0.018
    y_temple = float(0.5 * (L3[33, 1] + L3[263, 1])) + 0.020

    ear_v = (np.abs(V[:, 0] - x_mid) > 0.070) & (hwp > 0.5) & (V[:, 2] > z_eye - 0.05) & (V[:, 2] < z_eye + 0.03)
    y_earfront = float(np.percentile(V[ear_v, 1], 2)) - 0.004 if np.any(ear_v) else (y_tragus - 0.012)
    # Account for Stage 3's 23 px (~10.5 mm) secondary-view hair dilation margin near sideburns
    z_side_hair = z_side + 0.011

    av_map = {v.name: v for v in audit.views}

    # Select primary calibrated front view for Lab skin & hair Gaussian training
    front_cands = []
    for cname, cam in cameras.items():
        if _is_non_head_view(cname) or cam.get("kind") != "front":
            continue
        rv = av_map.get(cname)
        if rv is None or not (rv.masks_dir and rv.landmarks_path and Path(rv.landmarks_path).exists()):
            continue
        prio = (10 if cname.lower().startswith("03-") else 0) + (
            5 if cam.get("method") in ("pnp_landmarks", "known_camera", "profile_calibrated") else 0
        )
        front_cands.append((prio, cname, rv))
    if not front_cands:
        return {"skipped": True, "reason": "no_front_view"}

    _, front_name, fv = max(front_cands, key=lambda x: x[0])
    bgr_f = cv2.imread(str(fv.image_path))
    if bgr_f is None:
        return {"skipped": True, "reason": "failed_to_read_front_image"}
    lab_f = cv2.cvtColor(bgr_f.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    Hf, Wf = lab_f.shape[:2]
    md_f = Path(fv.masks_dir)
    skin0_f = _read_heuristic_mask(md_f, "skin.png")
    hair0_f = _read_heuristic_mask(md_f, "hair.png")
    if skin0_f is None or hair0_f is None:
        return {"skipped": True, "reason": "missing_front_masks"}

    lm_f2 = np.load(fv.landmarks_path).astype(np.float64)
    if float(lm_f2.max()) <= 1.5:
        lm_f2 = lm_f2.copy()
        lm_f2[:, 0] *= float(Wf)
        lm_f2[:, 1] *= float(Hf)
    yy_f, _ = np.mgrid[0:Hf, 0:Wf]
    core = cv2.erode(skin0_f.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    core &= (yy_f > lm_f2[[105, 334], 1].max() + 6) & (yy_f < lm_f2[13, 1] - 4)
    eye_poly = np.zeros((Hf, Wf), dtype=np.uint8)
    for e_ids in (
        [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    ):
        cv2.fillPoly(eye_poly, [np.rint(lm_f2[e_ids]).astype(np.int32)], 1)
    core &= ~(cv2.dilate(eye_poly, np.ones((25, 25), np.uint8)) > 0)
    hair_s = hair0_f & (yy_f < lm_f2[10, 1] - 0.06 * Hf)

    G_skin = _fit_lab_gaussian(lab_f[core])
    G_hair = _fit_lab_gaussian(lab_f[hair_s])
    if G_skin is None or G_hair is None:
        return {"skipped": True, "reason": "insufficient_skin_or_hair_samples"}

    view_reports: dict[str, Any] = {}
    refined_masks_dirs: dict[str, str] = {}
    origin_mask_sha256: dict[str, dict[str, str]] = {}
    tiles: list[np.ndarray] = []
    for cname, cam in cameras.items():
        if _is_non_head_view(cname):
            continue
        if cam.get("kind") not in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right"):
            continue
        if cam.get("method") == "canonical_portrait":
            continue
        rv = av_map.get(cname)
        if rv is None or not rv.masks_dir:
            continue
        md = Path(rv.masks_dir)
        skin0, skin_sha, _ = _read_heuristic_mask_with_sha(md, "skin.png")
        hair0, hair_sha, _ = _read_heuristic_mask_with_sha(md, "hair.png")
        fg0, fg_sha, fg_src = _read_heuristic_mask_with_sha(md, "head_silhouette.png")
        shirt0, shirt_sha, _ = _read_heuristic_mask_with_sha(md, "shirt.png")
        if skin0 is None or hair0 is None or fg0 is None:
            continue
        view_shas: dict[str, str] = {}
        if skin_sha is not None:
            view_shas["skin.png"] = skin_sha
        if hair_sha is not None:
            view_shas["hair.png"] = hair_sha
        if fg_sha is not None:
            view_shas["head_silhouette.png"] = fg_sha
        if shirt_sha is not None:
            view_shas["shirt.png"] = shirt_sha
        if view_shas:
            origin_mask_sha256[cname] = view_shas
        bgr = cv2.imread(str(rv.image_path))
        if bgr is None:
            continue
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)
        skin1, hair1, st_v = refine_single_view_masks(
            bgr,
            skin0,
            hair0,
            shirt0,
            fg0,
            verts=V,
            faces=F,
            K=K,
            R=R,
            t=t,
            G_skin=G_skin,
            G_hair=G_hair,
            z_hairline=z_hairline,
            z_brow=z_brow,
            z_eye=z_eye,
            z_side_hair=z_side_hair,
            z_chin=z_chin,
            y_tragus=y_tragus,
            y_temple=y_temple,
            y_earfront=y_earfront,
        )
        view_reports[cname] = st_v
        if not st_v.get("skipped"):
            shirt_clean: np.ndarray | None = None
            if shirt0 is not None:
                shirt_clean = (shirt0 & (~skin1)) if st_v.get("shirt_cleaned_px", 0) > 0 else shirt0
            if out_masks_root is not None:
                dest_dir = Path(out_masks_root) / cname / "masks"
                dest_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dest_dir / "skin.png"), skin1.astype(np.uint8) * 255)
                cv2.imwrite(str(dest_dir / "hair.png"), hair1.astype(np.uint8) * 255)
                if shirt_clean is not None:
                    cv2.imwrite(str(dest_dir / "shirt.png"), shirt_clean.astype(np.uint8) * 255)
                if fg_src is not None and (md / fg_src).exists():
                    (dest_dir / "head_silhouette.png").write_bytes((md / fg_src).read_bytes())
                refined_masks_dirs[cname] = str(dest_dir)
            if mutate_ingest_in_place:
                cv2.imwrite(str(md / "skin.png"), skin1.astype(np.uint8) * 255)
                cv2.imwrite(str(md / "hair.png"), hair1.astype(np.uint8) * 255)
                if shirt0 is not None and st_v.get("shirt_cleaned_px", 0) > 0 and shirt_clean is not None:
                    cv2.imwrite(str(md / "shirt.png"), shirt_clean.astype(np.uint8) * 255)
                if out_masks_root is None:
                    refined_masks_dirs[cname] = str(md)
            print(
                f"[mask_refine] {cname}: skin {st_v['skin_px_before']} -> {st_v['skin_px_after']} "
                f"(+{st_v['skin_added_px']}/-{st_v['skin_removed_px']}), hair {st_v['hair_px_before']} -> "
                f"{st_v['hair_px_after']}, wisps={st_v['forehead_wisps_px']}, hanging={st_v['has_hanging_hair']}",
                flush=True,
            )
            if diag_out_path is not None:
                ov = bgr.astype(np.float32)
                for mk, col in ((skin1, (0, 255, 0)), (hair1, (255, 0, 0))):
                    ov[mk] = ov[mk] * 0.6 + np.asarray(col, dtype=np.float32) * 0.4
                if shirt_clean is not None:
                    ov[shirt_clean] = ov[shirt_clean] * 0.6 + np.array([0, 0, 255], dtype=np.float32) * 0.4
                tiles.append(cv2.resize(ov.astype(np.uint8), (512, 512), interpolation=cv2.INTER_AREA))

    if diag_out_path is not None and tiles:
        dp = Path(diag_out_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dp), np.hstack(tiles))

    return {
        "skipped": False,
        "front_model_view": front_name,
        "skin_lab_mean": np.round(G_skin[0], 1).tolist(),
        "hair_lab_mean": np.round(G_hair[0], 1).tolist(),
        "refined_masks_root": str(Path(out_masks_root)) if out_masks_root is not None else None,
        "refined_masks_dirs": refined_masks_dirs,
        "origin_mask_sha256": origin_mask_sha256,
        "views": view_reports,
    }
