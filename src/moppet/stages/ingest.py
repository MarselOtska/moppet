"""Stage 0: Reference image ingestion, landmark detection, SAM2/fallback masks, Gabor hair & Marigold signals."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from moppet.core.gpu_guard import GpuGuard
from moppet.core.paths import find_marigold_model
from moppet.schema import ColorPalette, IngestAudit, ReferenceView, ViewKind, save_json

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _non_eye_detail(stem: str) -> bool:
    """Keep explicitly labelled texture plates out of pose and iris estimation."""
    s = stem.lower()
    tokens = set(re.findall(r"[a-z]+", s))
    if {"mouth", "interior"} <= tokens:
        return True
    hands = {"hand", "hands", "palm", "palms", "nail", "nails", "fingernails"}
    # Numbered detail slots can contain other anatomy even if marked left/right.
    if re.search(r"(?:^|[. _-])06-[0-9]{2}(?:$|[. _-])", s):
        return bool(tokens & (hands | {"teeth", "mouth", "oral", "gums", "dental", "tongue", "lip", "lips"}))
    # Viseme captions often describe visible teeth. Poses can mention hands.
    if s.startswith(("04-", "05-")) or tokens & {
        "body", "fullbody", "standing", "pose", "viseme", "expression", "expr",
        "smile", "smiling", "angry", "blink",
    } or ("full" in tokens and tokens & {"front", "profile", "side", "back"}):
        return False
    return bool(tokens & (hands | {"teeth"}))


def classify_view_kind(filename: str) -> ViewKind:
    """Infer canonical ViewKind from common turnaround filename patterns."""
    s = filename.lower()
    if _non_eye_detail(s):
        return "unknown"
    if re.search(r"(?:^|[. _-])(?:eyes?[. _-]closed|blink)(?:$|[. _-])", s):
        return "expression"
    if (
        re.search(r"(?:^|[. _-])(?:left[. _-]eye|right[. _-]eye|eye[. _-]close(?:up)?|iris)(?:$|[. _-])", s)
        or re.search(r"(?:^|[. _-])06-0[45](?:$|[. _-])", s)
    ):
        return "eye_closeup"
    if any(k in s for k in ("body_front", "full_front", "fullbody", "standing")):
        return "body_front"
    if any(k in s for k in ("body_profile", "body_side")):
        return "body_profile"
    if any(k in s for k in ("expr", "smile", "angry", "viseme", "mouth_shape")) or s.startswith(("04-", "05-")):
        return "expression"
    if any(k in s for k in ("tq_back", "threequarter_back", "3q_back", "3quarter-back", "3quarter_back", "back_tq", "back-3q", "quartes-back", "quarters-back", "03-04", "02-04")):
        return "three_quarter_back_left" if "left" in s else "three_quarter_back_right"
    if any(k in s for k in ("back", "rear", "03-05")):
        return "back"
    if any(k in s for k in ("three_quarter", "threequarter", "3q", "tq", "45-degree", "03-02")):
        return "three_quarter_left" if "left" in s else "three_quarter_right"
    if any(k in s for k in ("profile", "side", "left", "right", "03-03")):
        if "left" in s:
            return "profile_left"
        return "profile_right"
    if any(k in s for k in ("front", "03-01")):
        return "front"
    return "unknown"


def compute_gabor_orientation_field(
    img_rgb: np.ndarray,
    hair_mask: np.ndarray,
    n_orientations: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense 2D hair orientation angle, coherence, and part-line divergence via Gabor bank.

    Pure classical OpenCV/NumPy — zero license constraints.
    Returns (tangent_xy [H,W,2], coherence [H,W], part_score [H,W]).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    max_resp = np.full((h, w), -1.0, dtype=np.float32)
    second_resp = np.full((h, w), -1.0, dtype=np.float32)
    best_theta = np.zeros((h, w), dtype=np.float32)

    thetas = np.linspace(0.0, np.pi, n_orientations, endpoint=False)
    for theta in thetas:
        # Gabor kernel detects edges perpendicular to theta; strand tangent is theta + pi/2
        resp_acc = np.zeros((h, w), dtype=np.float32)
        for ksize, sigma, lambd in ((15, 2.5, 5.5), (21, 4.0, 9.0)):
            kern = cv2.getGaborKernel((ksize, ksize), sigma, float(theta), lambd, 0.5, 0.0, ktype=cv2.CV_32F)
            kern -= kern.mean()
            r = np.abs(cv2.filter2D(gray, cv2.CV_32F, kern))
            resp_acc += r
        better = resp_acc > max_resp
        second_resp = np.where(better, max_resp, np.maximum(second_resp, resp_acc))
        max_resp = np.where(better, resp_acc, max_resp)
        best_theta = np.where(better, float(theta) + 0.5 * np.pi, best_theta)

    coherence = np.clip((max_resp - second_resp) / np.maximum(max_resp, 1e-4), 0.0, 1.0)
    coherence *= (hair_mask > 0.5).astype(np.float32)

    tx = np.cos(best_theta)
    ty = np.sin(best_theta)
    # Orient consistently downward (ty >= 0) except near part apex
    flip = ty < 0
    tx = np.where(flip, -tx, tx)
    ty = np.where(flip, -ty, ty)
    tangent = np.stack([tx, ty], axis=-1).astype(np.float32)

    # Part-line divergence: horizontal derivative of tx on upper half of hair mask
    dtx_dx = cv2.Sobel(tx, cv2.CV_32F, 1, 0, ksize=5)
    part_score = np.clip(np.abs(dtx_dx) * coherence, 0.0, 1.0)
    return tangent, coherence, part_score


def _segment_heuristic(
    img_rgb: np.ndarray,
    kind: ViewKind,
    landmarks_2d: np.ndarray | None = None,
    shared_skin_lab: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Lab-chroma + border flood-fill foreground / skin / hair / shirt segmentation (zero Swiss-cheese hair)."""
    h, w = img_rgb.shape[:2]
    # 1. Estimate studio background from border pixels and flood-fill ONLY background connected to edges
    #    so interior hair highlights/shadows never get punched with holes!
    border = np.concatenate([img_rgb[0, :], img_rgb[-1, :], img_rgb[:, 0], img_rgb[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    # Studio backdrops are usually a smooth gradient, not one colour: fit a quadratic surface per channel to the outer border band
    # (robust, 3 IRLS passes) and measure distance to THAT; falls back to the median colour when the fit is poor.
    bw = max(4, int(min(h, w) * 0.04))
    yy_b, xx_b = np.mgrid[0:h, 0:w]
    band = np.zeros((h, w), bool); band[:bw, :] = True; band[-bw:, :] = True; band[:, :bw] = True; band[:, -bw:] = True
    xn = (xx_b / max(w - 1, 1) - 0.5).astype(np.float32); yn = (yy_b / max(h - 1, 1) - 0.5).astype(np.float32)
    basis = np.stack([np.ones_like(xn), xn, yn, xn * yn, xn * xn, yn * yn], -1)
    Bb = basis[band]; wts = np.ones(len(Bb), np.float32); bg_fit = np.zeros((h, w, 3), np.float32); ok_fit = True
    for ch in range(3):
        yv = img_rgb[..., ch][band].astype(np.float32); wv = np.ones(len(yv), np.float32)
        for _ in range(3):
            coef = np.linalg.lstsq(Bb * wv[:, None], yv * wv, rcond=None)[0]
            r = yv - Bb @ coef; sig = max(float(np.median(np.abs(r))) * 1.4826, 2.0); wv = 1.0 / np.maximum(1.0, np.abs(r) / (2.5 * sig))
        bg_fit[..., ch] = basis @ coef
        if float(np.median(np.abs(r))) > 12.0: ok_fit = False
    def _bg_from(model):
        d = np.linalg.norm(img_rgb.astype(np.float32) - model, axis=-1)
        num_bg, bg_lbl = cv2.connectedComponents((d < 16.0).astype(np.uint8), connectivity=4)
        bl = set(np.unique(np.concatenate([bg_lbl[0, :], bg_lbl[-1, :], bg_lbl[:, 0], bg_lbl[:, -1]]))); bl.discard(0)
        # Enclosed backdrop (gap between the legs / arms akimbo / under the arm): a large component that matches the backdrop model tightly is background,
        # even when a cast shadow or the feet keep it from touching the border. Small interior hair highlights stay foreground.
        n2, lbl2, st2, _ = cv2.connectedComponentsWithStats((d < 9.0).astype(np.uint8), connectivity=4)
        big = [i for i in range(1, n2) if st2[i, cv2.CC_STAT_AREA] >= 0.0012 * h * w and st2[i, cv2.CC_STAT_AREA] > 3.0 * min(st2[i, cv2.CC_STAT_WIDTH], st2[i, cv2.CC_STAT_HEIGHT]) ** 1.2]
        out = np.isin(bg_lbl, list(bl))
        if big:
            enc = np.isin(lbl2, big)
            for _ in range(10):      # hysteresis: grow into neighbouring pixels that are still close to the backdrop model
                enc = enc | (cv2.dilate(enc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (d < 14.0))
            out |= enc
        return d, out
    bg_dist, is_bg = _bg_from(bg_fit if ok_fit else bg_med[None, None, :])
    if ok_fit:
        # Refine the backdrop model on ALL confident background (not just the border band): studio floors/cycloramas are not quadratic over the
        # frame, and the gap between the legs / under the arms of a full-body view is background that only an interior-aware model recognises.
        sure = cv2.erode(is_bg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fgd = cv2.dilate((~is_bg).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        for _ in range(2):
            train = sure & ~fgd
            if train.sum() < 2000: break
            sel = np.flatnonzero(train.ravel()); sel = sel[:: max(1, len(sel) // 40000)]
            b3 = np.stack([np.ones_like(xn), xn, yn, xn * yn, xn * xn, yn * yn, xn * xn * yn, xn * yn * yn, xn ** 3, yn ** 3], -1).astype(np.float32)
            Bt = b3.reshape(-1, b3.shape[-1])[sel]; model = np.zeros((h, w, 3), np.float32); okr = True
            for ch in range(3):
                yv = img_rgb[..., ch].ravel()[sel].astype(np.float32); wv = np.ones(len(yv), np.float32)
                for _i in range(3):
                    coef = np.linalg.lstsq(Bt * wv[:, None], yv * wv, rcond=None)[0]; r = yv - Bt @ coef
                    sig = max(float(np.median(np.abs(r))) * 1.4826, 1.5); wv = 1.0 / np.maximum(1.0, np.abs(r) / (2.5 * sig))
                model[..., ch] = b3 @ coef; okr &= float(np.median(np.abs(r))) < 8.0
            if not okr: break
            bg_dist, is_bg = _bg_from(model)
            sure = cv2.erode(is_bg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; fgd = cv2.dilate((~is_bg).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    fg = (~is_bg).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep largest connected component as head/subject silhouette
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if num_lbl > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == largest).astype(np.uint8)

    # 2. Convert to CIE Lab to cleanly separate skin chrominance (e.g. lavender OR peach) from hair (e.g. blonde/brown)
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    face_oval = np.zeros((h, w), dtype=np.uint8)
    forehead_top_y = int(h * 0.28)
    face_cx = w * 0.5
    face_half_w = w * 0.25
    chin_y = int(h * 0.68)

    if landmarks_2d is not None and len(landmarks_2d) >= 468:
        pts468 = landmarks_2d[:468]
        hull = cv2.convexHull(pts468.astype(np.int32))
        cv2.fillConvexPoly(face_oval, hull, 1)
        forehead_top_y = int(np.percentile(pts468[:, 1], 2))
        chin_y = int(np.percentile(pts468[:, 1], 98))
        face_cx = float(np.median(pts468[:, 0]))
        face_half_w = max(40.0, float(np.percentile(pts468[:, 0], 98) - np.percentile(pts468[:, 0], 2)) * 0.52)
        # Sample pure skin Lab from cheek/forehead interior of face_oval (exclude dark eyes/lips via luminance IQR)
        ov_er = cv2.erode(face_oval, np.ones((15, 15), np.uint8)) > 0
        if ov_er.sum() > 200:
            ov_labs = img_lab[ov_er]
            l_lo, l_hi = np.percentile(ov_labs[:, 0], [30, 85])
            pure = ov_labs[(ov_labs[:, 0] >= l_lo) & (ov_labs[:, 0] <= l_hi)]
            skin_lab = np.median(pure if len(pure) > 50 else ov_labs, axis=0)
        else:
            skin_lab = np.median(img_lab[face_oval > 0], axis=0)
        # Slightly erode top forehead edge by 4px so forehead hairline bangs stay hair
        face_oval = cv2.erode(face_oval, np.ones((5, 5), np.uint8))
    elif shared_skin_lab is not None:
        skin_lab = shared_skin_lab.astype(np.float32)
    else:
        cx0, cx1 = int(w * 0.38), int(w * 0.62)
        cy0, cy1 = int(h * 0.36), int(h * 0.56)
        c_fg = fg[cy0:cy1, cx0:cx1] > 0
        skin_lab = np.median(img_lab[cy0:cy1, cx0:cx1][c_fg], axis=0) if c_fg.any() else np.array([150.0, 136.0, 140.0], np.float32)

    # Chrominance distance (Lab a*, b*) separates lavender skin from warm platinum hair even at identical luminance!
    ab_dist = np.linalg.norm(img_lab[..., 1:] - skin_lab[None, None, 1:], axis=-1)
    l_dist = np.abs(img_lab[..., 0] - skin_lab[0])
    yy_px = np.arange(h)[:, None]
    xx_px = np.arange(w)[None, :]
    yy = yy_px / max(h - 1, 1)

    # Shirt mask: dark studio clothing below collarbone/neck.
    # R02 fix: Anchor below yy=0.78 and NEVER flood-grow upward into the under-chin throat shadow/beard!
    lum = (0.2126 * img_rgb[..., 0] + 0.7152 * img_rgb[..., 1] + 0.0722 * img_rgb[..., 2]) / 255.0
    neck_guard_y = int(round(chin_y + max(0.28 * (h - chin_y), 0.09 * h)))
    shirt_seed = (fg > 0) & (yy > 0.78) & (lum < 0.34) & (ab_dist > 9.0)
    if np.any(shirt_seed):
        # Allow shoulders/collar edges on sides, but keep central throat directly under chin strictly skin!
        in_upper_throat = (yy_px < neck_guard_y) & (np.abs(xx_px - face_cx) < face_half_w * 0.92)
        shirt_cand = (fg > 0) & (yy_px >= max(0, chin_y + 18)) & (~in_upper_throat) & (lum < 0.36) & (ab_dist > 8.5)
        n_sc, sc_lbl = cv2.connectedComponents(shirt_cand.astype(np.uint8), connectivity=8)
        seed_ids = set(np.unique(sc_lbl[shirt_seed]))
        seed_ids.discard(0)
        shirt = np.isin(sc_lbl, list(seed_ids)).astype(np.uint8)
    else:
        shirt = shirt_seed.astype(np.uint8)
    shirt = cv2.morphologyEx(shirt, cv2.MORPH_CLOSE, kernel)

    if kind in ("back", "three_quarter_back_left", "three_quarter_back_right"):
        # On back views, skin is ONLY the lower neck/ears (below y=0.62) matching skin Lab chrominance
        skin_cand = (fg > 0) & (shirt == 0) & (yy > 0.56) & (ab_dist < 11.5) & (l_dist < 55.0)
        skin = skin_cand.astype(np.uint8)
    else:
        # On front / 3/4 / profile views: face_oval + neck/ear skin matching tight Lab chroma strictly below forehead hairline
        in_skin_region = (yy_px >= forehead_top_y) & (
            (yy_px >= chin_y - 25) | (np.abs(xx_px - face_cx) < face_half_w * 1.48)
        )
        skin_cand = (fg > 0) & (shirt == 0) & in_skin_region & (ab_dist < 12.0) & (l_dist < 55.0)
        skin = np.maximum(face_oval, skin_cand.astype(np.uint8))

    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)

    # 3. Solid Hair mask: everything foreground that is NOT skin, NOT face_oval, and NOT dark shirt!
    if kind in ("back", "three_quarter_back_left", "three_quarter_back_right"):
        hair = ((fg > 0) & (skin == 0) & (shirt == 0) & (yy < 0.85)).astype(np.uint8)
    else:
        hair = ((fg > 0) & (skin == 0) & (face_oval == 0) & (shirt == 0) & (yy < 0.85)).astype(np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # Keep only hair regions not overlapping face_oval
    hair = (hair & (1 - face_oval)).astype(np.uint8)

    return {
        "head_silhouette": fg * 255,
        "skin": skin * 255,
        "hair": hair * 255,
        "shirt": shirt * 255,
        "_skin_lab": skin_lab,
    }


def _try_sam2_segment(img_rgb: np.ndarray, kind: ViewKind, landmarks_2d: np.ndarray | None) -> dict[str, np.ndarray] | None:
    """Use SAM 2 (Apache-2.0) when installed and GPU available, else return None for fallback."""
    try:
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

        if not torch.cuda.is_available():
            return None
        # SAM2 checkpoint discovery could be wired via MOPPET_SAM2_MODEL; skip cleanly if absent
        return None
    except Exception:
        return None


_MARIGOLD_BACKEND = "marigold_v1_1_cuda"
_MAX_EDGE, _STEPS, _ENSEMBLE = 768, 4, 3
_MARIGOLD_RECEIPT = "marigold.sha256"
_MARIGOLD_FILES = ("marigold_meta.json", "normal.npy", "iid_albedo.npy", "iid_roughness.npy")


_NOISE_POLICY = "per-model-resized-rgb-sha256-v1"
_MARIGOLD_MODELS = ("marigold-normals-v1-1", "marigold-iid-appearance-v1-1")


def _model_digest(name: str) -> str:
    """Hash the local prediction components, including any cached HF snapshot."""
    model = find_marigold_model(name)
    root = Path(model)
    if not root.is_dir():
        from huggingface_hub import try_to_load_from_cache

        index = try_to_load_from_cache(model, "model_index.json")
        if not isinstance(index, str):
            raise FileNotFoundError(name)
        # The symlink target is a blob, not the directory used by from_pretrained.
        root = Path(index).parent

    components = ("text_encoder", "unet", "vae")
    paths = [root / "model_index.json"]
    for component in (*components, "scheduler", "tokenizer"):
        files = sorted(p for p in (root / component).rglob("*") if p.is_file())
        if component in components and not any(p.suffix in {".safetensors", ".bin"} for p in files):
            raise FileNotFoundError(f"{name}/{component}")
        paths.extend(files)
    hashes = {}
    for path in paths:
        with path.open("rb") as f:
            hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _prediction_key(neural: bool, memo: dict[bool, str | None]) -> str | None:
    """Share the model scan across views, never across ingest or fit invocations."""
    if neural not in memo:
        try:
            versions = [np.__version__, cv2.__version__, metadata.version("Pillow")]
            if neural:
                versions.extend(metadata.version(pkg) for pkg in ("torch", "diffusers", "transformers"))
                versions.append(_NOISE_POLICY)
                versions.extend(_model_digest(name) for name in _MARIGOLD_MODELS)
            memo[neural] = hashlib.sha256(json.dumps(versions).encode()).hexdigest()
        except (OSError, ImportError, ValueError):
            memo[neural] = None
    return memo[neural]


def _marigold_fingerprint(directory: Path, source_sha256: str, producer: str) -> str:
    """Bind a completed map set to its input bytes, producer and extraction settings."""
    key = hashlib.sha256(f"{_MARIGOLD_BACKEND}/{_MAX_EDGE}/{_STEPS}/{_ENSEMBLE}/fp16/2".encode("ascii"))
    key.update(bytes.fromhex(producer))
    key.update(bytes.fromhex(source_sha256))
    for name in _MARIGOLD_FILES:
        with (directory / name).open("rb") as f:
            key.update(hashlib.file_digest(f, "sha256").digest())
    return key.hexdigest()


def _check_marigold_cache(
    directory: Path, source_sha256: str | None, width: int, height: int, memo: dict[bool, str | None]
) -> tuple[str | None, str]:
    """Reject partial writes, mismatched inputs and old caches without a receipt."""
    if not source_sha256 or len(source_sha256) != 64:
        return None, "missing source digest"
    try:
        marker = (directory / _MARIGOLD_RECEIPT).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None, "missing receipt or unreadable digest"
    try:
        meta = json.loads((directory / "marigold_meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or (meta.get("width"), meta.get("height")) != (width, height):
            return None, "invalid metadata or size mismatch"
        backend = meta.get("backend")
        if not isinstance(backend, str) or not (
            backend == _MARIGOLD_BACKEND or backend.startswith("cpu_intrinsic_fallback (")
        ):
            return None, "unknown backend"
        producer = _prediction_key(backend == _MARIGOLD_BACKEND, memo)
        if producer is None:
            return None, "unverified model or dependency"
        if marker != _marigold_fingerprint(directory, source_sha256, producer):
            return None, "digest mismatch (input, model, settings, dependencies or maps)"
        return backend, "verified"
    except (OSError, ValueError):
        return None, "incomplete or malformed map set"


def _load_neural_normals(
    view: ReferenceView,
    *,
    memo: dict[bool, str | None] | None = None,
    decisions: dict[str, str] | None = None,
) -> np.ndarray | None:
    """Keep Sobel estimates and unverified legacy maps out of the shape objective."""
    def reject(reason: str) -> None:
        if decisions is not None:
            decisions[view.name] = reason
        logging.getLogger(__name__).warning(
            "%s: skipped normal term (%s). Rerun ingest with the intended weights and environment.",
            view.name, reason,
        )

    if not view.normal_path:
        reject("no normal map")
        return None
    path = Path(view.normal_path)
    if path.name != "normal.npy":
        reject("unexpected map filename")
        return None
    backend, reason = _check_marigold_cache(
        path.parent, view.source_sha256, view.width, view.height, memo if memo is not None else {}
    )
    if backend != _MARIGOLD_BACKEND:
        reject("CPU fallback" if backend else reason)
        return None
    try:
        normals = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        reject("unreadable normal map")
        return None
    if (
        not isinstance(normals, np.ndarray)
        or normals.shape != (view.height, view.width, 3)
        or normals.dtype != np.float32
        or not np.isfinite(normals).all()
    ):
        reject("invalid normal samples or shape")
        return None
    if decisions is not None:
        decisions[view.name] = "verified neural input"
    return normals


def _predict_marigold(pipe: Any, image: Image.Image, model: str) -> Any:
    """Make each view independent of cache hits, batch order and global RNG state."""
    import torch

    digest = hashlib.sha256(f"{_NOISE_POLICY}/{model}/{image.size}/{image.mode}".encode())
    digest.update(image.tobytes())
    seed = int.from_bytes(digest.digest()[:8], "big")
    stream = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(image, num_inference_steps=_STEPS, ensemble_size=_ENSEMBLE, generator=stream)


def _extract_marigold_batch_or_fallback(
    imgs_rgb: list[np.ndarray],
    use_gpu_marigold: bool = True,
    gpu_policy: str = "fail_fast",
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """W-206: Two-pass Marigold batch runner — loads Normals once, unloads, loads IID once (instead of 2N reloads!).

    Loops per image inside each pipeline so varying aspect ratios/sizes never require batch padding.
    Falls back cleanly to deterministic CPU intrinsics when CUDA/diffusers is unavailable.
    """
    if not imgs_rgb:
        return []
    fallback_reason = "cpu_only_flag"
    if use_gpu_marigold:
        fallback_reason = "cuda_not_available"
        try:
            import torch
            import diffusers

            if torch.cuda.is_available():
                with GpuGuard(min_free_mb=6144, policy=gpu_policy):
                    prepared: list[tuple[Image.Image, int, int]] = []
                    for img_rgb in imgs_rgb:
                        h, w = img_rgb.shape[:2]
                        pil_img = Image.fromarray(img_rgb)
                        scale = _MAX_EDGE / max(h, w)
                        rw, rh = (int(round(w * scale)), int(round(h * scale))) if scale < 1.0 else (w, h)
                        prepared.append((pil_img.resize((rw, rh), Image.LANCZOS), h, w))

                    norm_id = find_marigold_model(_MARIGOLD_MODELS[0])
                    pipe_n = diffusers.MarigoldNormalsPipeline.from_pretrained(
                        norm_id, variant="fp16", dtype=torch.float16
                    ).to("cuda")
                    normals_out: list[np.ndarray] = []
                    try:
                        for pil_small, h, w in prepared:
                            out_n = _predict_marigold(pipe_n, pil_small, _MARIGOLD_MODELS[0])
                            n_small = out_n.prediction[0].astype(np.float32)
                            n_full = cv2.resize(n_small, (w, h), interpolation=cv2.INTER_LINEAR)
                            n_full /= np.maximum(np.linalg.norm(n_full, axis=-1, keepdims=True), 1e-6)
                            normals_out.append(n_full)
                    finally:
                        del pipe_n
                        torch.cuda.empty_cache()

                    iid_id = find_marigold_model(_MARIGOLD_MODELS[1])
                    pipe_i = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(
                        iid_id, variant="fp16", dtype=torch.float16
                    ).to("cuda")
                    results: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
                    try:
                        for idx, (pil_small, h, w) in enumerate(prepared):
                            out_i = _predict_marigold(pipe_i, pil_small, _MARIGOLD_MODELS[1])
                            alb_small = out_i.prediction[0].astype(np.float32)
                            rgh_small = out_i.prediction[1][..., 0].astype(np.float32)
                            alb_full = np.clip(cv2.resize(alb_small, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
                            rgh_full = np.clip(cv2.resize(rgh_small, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
                            results.append((normals_out[idx], alb_full, rgh_full, _MARIGOLD_BACKEND))
                    finally:
                        del pipe_i
                        torch.cuda.empty_cache()
                    return results
        except Exception as exc:
            fallback_reason = type(exc).__name__
            logging.getLogger(__name__).warning(
                "Marigold batch failed (%s). Using CPU estimates.", fallback_reason
            )
    return [_cpu_intrinsics(im, fallback_reason) for im in imgs_rgb]


def _extract_marigold_or_fallback(
    img_rgb: np.ndarray,
    use_gpu_marigold: bool = True,
    gpu_policy: str = "fail_fast",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Run Marigold-Normals v1.1 & Marigold-IID-Appearance v1.1 (local diffusers) or deterministic CPU fallback.

    Returns (normal_opengl [H,W,3] in [-1,1], iid_albedo [H,W,3] in [0,1], iid_roughness [H,W] in [0,1], backend).
    """
    return _extract_marigold_batch_or_fallback(
        [img_rgb], use_gpu_marigold=use_gpu_marigold, gpu_policy=gpu_policy
    )[0]


def _cpu_intrinsics(
    img_rgb: np.ndarray, fallback_reason: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    h, w = img_rgb.shape[:2]

    # Deterministic CPU fallback: shape-from-shading normal estimate + Retinex intrinsic albedo/roughness
    img_f = img_rgb.astype(np.float32) / 255.0
    lum = 0.2126 * img_f[..., 0] + 0.7152 * img_f[..., 1] + 0.0722 * img_f[..., 2]
    lum_s = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(w, h) * 0.008)
    gx = cv2.Sobel(lum_s, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(lum_s, cv2.CV_32F, 0, 1, ksize=5)
    # OpenGL normal space: +X right, +Y up, +Z toward camera
    nx = -gx * 2.5
    ny = gy * 2.5
    nz = np.ones_like(nx)
    n_est = np.stack([nx, ny, nz], axis=-1)
    n_est /= np.maximum(np.linalg.norm(n_est, axis=-1, keepdims=True), 1e-6)

    # Low-frequency shading via large Gaussian blur of luminance
    shading_lf = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(w, h) * 0.05)
    shading_norm = np.clip(shading_lf / max(float(np.median(shading_lf)), 0.1), 0.55, 1.65)
    alb_est = np.clip(img_f / shading_norm[..., None], 0.0, 1.0)
    # Roughness estimate: smooth mid-high baseline (~0.56) minus local specular peak indicator
    spec = np.clip((lum - shading_lf) * 2.0, 0.0, 0.35)
    rgh_est = np.clip(0.58 - spec, 0.22, 0.85).astype(np.float32)
    return n_est.astype(np.float32), alb_est.astype(np.float32), rgh_est, f"cpu_intrinsic_fallback ({fallback_reason})"


def _detect_landmarks_view(img_path: Path, mediapipe_model: Path | None) -> tuple[np.ndarray | None, str]:
    """Run MediaPipe Face Landmarker (478 pts) if installed; return (pts_2d, backend)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if mediapipe_model is not None and mediapipe_model.exists():
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(mediapipe_model)),
                num_faces=1,
            )
            # Release the native task and its dispatch thread even if an
            # individual reference fails to decode or returns no face.
            with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
                mp_img = mp.Image.create_from_file(str(img_path))
                res = detector.detect(mp_img)
            if res.face_landmarks:
                h, w = mp_img.height, mp_img.width
                pts = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)
                return pts, "mediapipe_478"
    except Exception:
        pass
    return None, "none"


def detect_facial_hair(
    img_rgb: np.ndarray,
    landmarks_2d: np.ndarray | None,
    skin_mask: np.ndarray | None = None,
) -> tuple[bool, float, list[str]]:
    """Detect human facial hair (beard, stubble, mustache) on a front portrait.

    Compares resolution-normalized high-frequency bristle texture energy and CIE L* follicle
    contrast in anatomical lower-face zones (`chin`, `jaw`, `mustache`) against clean upper-cheek
    & forehead skin. Palette-invariant (works on natural warm/deep skin AND fantasy/alien skin
    with freckles) and rejects uniform jaw shadow without bristle texture.

    Returns `(has_beard, beard_score_0_1, detected_regions)`.
    """
    if landmarks_2d is None or len(landmarks_2d) < 468:
        return False, 0.0, []
    h, w = img_rgb.shape[:2]
    lm = np.asarray(landmarks_2d[:468], dtype=np.float64).copy()
    if lm.size == 0:
        return False, 0.0, []
    if float(lm.max()) <= 1.5:
        lm[:, 0] *= float(w)
        lm[:, 1] *= float(h)

    ipd_px = float(np.linalg.norm(lm[263] - lm[33]))
    if ipd_px < 24.0:
        return False, 0.0, []

    # Rescale tight face bounding box to canonical IPD = 128 px for resolution-invariant filtering
    scale = 128.0 / ipd_px
    x0 = max(0, int(np.floor(lm[:, 0].min() - 0.35 * ipd_px)))
    y0 = max(0, int(np.floor(lm[:, 1].min() - 0.35 * ipd_px)))
    x1 = min(w, int(np.ceil(lm[:, 0].max() + 0.35 * ipd_px)))
    y1 = min(h, int(np.ceil(lm[:, 1].max() + 0.35 * ipd_px)))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return False, 0.0, []

    crop = img_rgb[y0:y1, x0:x1]
    cw = max(48, int(round((x1 - x0) * scale)))
    ch = max(48, int(round((y1 - y0) * scale)))
    crop_rs = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    lm_c = np.stack([(lm[:, 0] - x0) * (cw / float(x1 - x0)), (lm[:, 1] - y0) * (ch / float(y1 - y0))], axis=1)

    if skin_mask is not None and skin_mask.shape[:2] == (h, w):
        sk_raw = (cv2.resize(skin_mask[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        sk_rs = cv2.erode(sk_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        if int(sk_rs.sum()) < 100:
            sk_rs = sk_raw > 0
    else:
        sk_rs = np.ones((ch, cw), dtype=bool)

    def _poly_mask(idxs: list[int], erode_k: int = 0) -> np.ndarray:
        m = np.zeros((ch, cw), dtype=np.uint8)
        pts = np.rint(lm_c[idxs]).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        if erode_k >= 3:
            m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))
        return m > 0

    # Lip exclusion polygon (dilated slightly so vermilion border never contaminates chin/mustache)
    lip_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    lip_m = _poly_mask(lip_ids)
    lip_dil = cv2.dilate(lip_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0

    # Clean skin baseline: upper malar cheeks + center forehead (excluding eyes/brows/lips)
    cheek_r = _poly_mask([116, 117, 118, 119, 100, 126, 209, 49, 205, 50, 123], erode_k=3)
    cheek_l = _poly_mask([345, 346, 347, 348, 329, 355, 429, 279, 425, 280, 352], erode_k=3)
    forehead = _poly_mask([109, 10, 338, 297, 334, 296, 336, 9, 107, 66, 105, 67], erode_k=5)
    clean_ref = (cheek_r | cheek_l | forehead) & sk_rs & (~lip_dil)
    if int(clean_ref.sum()) < 80:
        clean_ref = (cheek_r | cheek_l | forehead) & (~lip_dil)
    if int(clean_ref.sum()) < 40:
        return False, 0.0, []

    # Anatomical facial hair zones
    chin_m = _poly_mask([17, 314, 405, 321, 375, 379, 400, 377, 152, 148, 176, 149, 150, 146, 91, 181, 84], erode_k=5) & (~lip_dil)
    jaw_r = _poly_mask([207, 187, 147, 177, 215, 138, 135, 169, 170, 140, 171, 148, 176, 149, 150, 136, 172, 58, 132], erode_k=5) & (~lip_dil)
    jaw_l = _poly_mask([427, 411, 376, 401, 435, 367, 364, 394, 395, 369, 396, 377, 400, 378, 379, 365, 397, 288, 361], erode_k=5) & (~lip_dil)
    jaw_m = (jaw_r | jaw_l) & (~chin_m)
    must_m = _poly_mask([2, 97, 98, 203, 206, 216, 186, 61, 40, 39, 37, 0, 267, 269, 270, 291, 410, 436, 426, 423, 327, 326], erode_k=3) & (~lip_dil)

    # Grayscale [0, 1] + CIE L* [0, 100]
    gray = cv2.cvtColor(crop_rs, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab_l = cv2.cvtColor(crop_rs, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)

    # High-frequency bristle energy (captures 1..4px hair follicles/stubble; ignores smooth 3D shading!)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=2.2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tex_map = np.abs(hp) * 2.5 + np.hypot(gx, gy) * 0.35

    ref_tex = max(float(np.median(tex_map[clean_ref])), 0.015)
    ref_p80 = max(float(np.percentile(tex_map[clean_ref], 80)), 0.025)
    ref_l = float(np.median(lab_l[clean_ref]))

    region_scores: dict[str, float] = {}
    for rname, rmask in (("chin", chin_m), ("jaw", jaw_m), ("mustache", must_m)):
        use_m = rmask & sk_rs if int((rmask & sk_rs).sum()) >= 35 else rmask
        if int(use_m.sum()) < 30:
            region_scores[rname] = 0.0
            continue
        z_tex = float(np.median(tex_map[use_m]))
        z_p80 = float(np.percentile(tex_map[use_m], 80))
        tex_ratio = z_tex / ref_tex
        p80_ratio = z_p80 / ref_p80
        peak_ratio = max(tex_ratio, 0.92 * p80_ratio)
        dark_drop = max(0.0, ref_l - float(np.percentile(lab_l[use_m], 30)))

        # Gate strictly on bristle texture energy so smooth jaw shadow never triggers a false positive
        s_tex = float(np.clip((peak_ratio - 1.45) / 1.45, 0.0, 1.0))
        s_dark = float(np.clip((dark_drop - 8.0) / 22.0, 0.0, 1.0))
        if s_tex < 0.18:
            region_scores[rname] = 0.0
        else:
            region_scores[rname] = float(np.clip(0.68 * s_tex + 0.32 * (0.40 * s_tex + 0.60) * s_dark, 0.0, 1.0))

    detected = [k for k, sc in region_scores.items() if sc >= 0.38]
    vals = sorted(region_scores.values(), reverse=True)
    beard_score = float(np.clip(0.65 * vals[0] + 0.35 * vals[1], 0.0, 1.0)) if len(vals) >= 2 else (vals[0] if vals else 0.0)
    has_beard = beard_score >= 0.42 and len(detected) >= 1
    return has_beard, round(beard_score, 3), detected


def _sample_palette(views_data: list[tuple[ReferenceView, np.ndarray, dict[str, np.ndarray]]]) -> ColorPalette:
    """Sample median skin & root/mid/tip hair colors from front + back reference masks."""
    skin_samples = []
    hair_root = []
    hair_mid = []
    hair_tip = []
    for rv, img_rgb, masks in views_data:
        img_f = img_rgb.astype(np.float32) / 255.0
        sm = masks["skin"] > 127
        hm = masks["hair"] > 127
        if rv.kind in ("front", "three_quarter_left", "three_quarter_right") and sm.sum() > 200:
            skin_samples.append(np.median(img_f[sm], axis=0))
        if rv.kind in ("eye_closeup", "expression", "unknown", "body_front", "body_profile"):
            continue
        low_n = rv.name.lower()
        if "body" in low_n or low_n.startswith(("02-", "04-", "05-", "06-")):
            continue
        if hm.sum() > 400:
            # Erode hair mask by 11px and exclude skin-colored pixels so clothing/skin never desaturate hair color!
            hm_er = cv2.erode(hm.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            hm_use = hm_er if hm_er.sum() > 250 else hm
            if sm.sum() > 200:
                s_med = np.median(img_f[sm], axis=0)
                not_skin_col = np.linalg.norm(img_f - s_med[None, None, :], axis=-1) > 0.14
                if (hm_use & not_skin_col).sum() > 200:
                    hm_use = hm_use & not_skin_col
            ys = np.nonzero(hm_use)[0]
            y_min, y_max = int(ys.min()), int(ys.max())
            span = max(y_max - y_min, 1)
            yy = np.arange(img_rgb.shape[0])[:, None]
            top_m = hm_use & (yy < y_min + 0.25 * span)
            mid_m = hm_use & (yy >= y_min + 0.25 * span) & (yy < y_min + 0.72 * span)
            bot_m = hm_use & (yy >= y_min + 0.72 * span)
            # Sample clean hair reflectance (slightly darker roots, luminous mid-shaft & tips)
            if top_m.any():
                hair_root.append(np.percentile(img_f[top_m], 32, axis=0))
            if mid_m.any():
                hair_mid.append(np.percentile(img_f[mid_m], 68, axis=0))
            if bot_m.any():
                hair_tip.append(np.percentile(img_f[bot_m], 78, axis=0))

    pal = ColorPalette()
    if skin_samples:
        s = np.median(skin_samples, axis=0)
        pal.skin_median_srgb = (float(s[0]), float(s[1]), float(s[2]))
    if hair_root:
        r = np.median(hair_root, axis=0)
        pal.hair_root_srgb = (float(r[0]), float(r[1]), float(r[2]))
    if hair_mid:
        m = np.median(hair_mid, axis=0)
        pal.hair_mid_srgb = (float(m[0]), float(m[1]), float(m[2]))
    if hair_tip:
        t = np.median(hair_tip, axis=0)
        pal.hair_tip_srgb = (float(t[0]), float(t[1]), float(t[2]))
    return pal


def _profile_face_bounds(
    foreground: np.ndarray,
    landmarks: np.ndarray | None,
) -> tuple[int, int, int, int] | None:
    """Return a half-open head ROI, excluding torso, clothing and crop boundaries."""
    height, width = foreground.shape[:2]
    rows, columns = np.nonzero(foreground)
    if len(rows) < 51:
        return None
    x0, x1 = int(columns.min()), int(columns.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    if landmarks is None or len(landmarks) < 468:
        # Unanchored cuts need an isolated, head-shaped silhouette. A
        # full-body side view can have background below both feet, so
        # checking the image boundary alone still picks the hips as chin.
        aspect = (y1 - y0) / (x1 - x0)
        if y1 == height or x0 == 0 or x1 == width or not 0.6 <= aspect <= 2.0:
            return None
        return x0, y0, x1, y1
    points = np.asarray(landmarks[:468, :2], dtype=np.float64)
    if not np.isfinite(points).all():
        return None
    top, bridge, tip, chin = points[[10, 6, 4, 152], 1]
    span = chin - top
    if span < 24 or not top < bridge < tip < chin or chin >= height:
        return None
    # Include the foreground beyond the estimated nose and underside of
    # the chin. Trim shoulder rows before searching for silhouette extrema.
    x0 = max(x0, int(np.floor(points[:, 0].min() - 0.22 * span)))
    x1 = min(x1, int(np.ceil(points[:, 0].max() + 0.22 * span)) + 1)
    y0 = max(y0, int(np.floor(top - 0.10 * span)))
    y1 = min(y1, int(np.ceil(chin + 0.09 * span)) + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    return x0, y0, x1, y1


def _profile_jaw_contour(
    foreground: np.ndarray,
    bounds: tuple[int, int, int, int],
    landmarks: np.ndarray,
    side: str,
) -> dict[str, tuple[float, float]]:
    """Find lower-face extrema within ordered, subject-relative mouth and chin bands."""
    x0, y0, x1, y1 = bounds
    roi = foreground[y0:y1, x0:x1]
    occupied = np.any(roi, axis=1)
    if side == "left":
        edge = x0 + np.argmax(roi, axis=1)
    else:
        edge = x1 - 1 - np.argmax(roi[:, ::-1], axis=1)

    y = np.arange(y0, y1)
    base, upper, lower, crease, chin = landmarks[[2, 13, 14, 18, 152], 1]
    if not base < upper <= lower + 2 or not lower < crease < chin:
        return {}
    split = 0.5 * (upper + lower)
    bands = {
        "upper_lip_protrusion": (base, split),
        "lower_lip_protrusion": (split, crease),
        "chin_pogonion": (crease, chin),
    }
    found = {}
    for key, (lo, hi) in bands.items():
        idx = np.flatnonzero(occupied & (y >= lo) & (y < hi))
        if len(idx) < 3:
            return {}
        anterior = edge[idx] if side == "right" else -edge[idx]
        i = idx[int(np.argmax(anterior))]
        found[key] = float(edge[i]), float(y[i])

    # Locate the underside of the chin on the actual contour. Do not
    # report a lip corner as the chin if the mouth projects further forward.
    margin = (chin - crease) * 0.5
    idx = np.flatnonzero(occupied & (y > found["chin_pogonion"][1]) & (np.abs(y - chin) <= margin))
    if len(idx) == 0:
        return {}
    candidates = np.column_stack((edge[idx], y[idx]))
    i = idx[int(np.argmin(np.linalg.norm(candidates - landmarks[152, :2], axis=1)))]
    found["chin_menton"] = float(edge[i]), float(y[i])
    return found


def _profile_outline(
    foreground: np.ndarray,
    bounds: tuple[int, int, int, int],
    landmarks: np.ndarray | None,
    side: str,
) -> tuple[dict[str, tuple[float, float]], str | None]:
    """Keep the silhouette fallback, but identify its estimated lower-face points."""
    from moppet.ingest.face_landmarks_v2 import extract_profile_silhouette_landmarks

    points = extract_profile_silhouette_landmarks(foreground, bounds, side=side)
    if landmarks is None or len(landmarks) < 468:
        return points, "missing facial anchors"
    jaw = _profile_jaw_contour(foreground, bounds, landmarks, side)
    if not jaw:
        return points, "no supported sequence of lip, chin and underside contour rows"
    points.update(jaw)
    return points, None


def run_ingest(
    refs_dir: str | Path,
    out_dir: str | Path,
    *,
    mediapipe_model: Path | None = None,
    use_gpu_marigold: bool = True,
    gpu_policy: str = "fail_fast",
    cameras_gt_path: str | Path | None = None,
    min_image_dim: int = 256,
) -> IngestAudit:
    """Ingest a folder of reference images and extract validated landmarks, anatomical masks, confidence maps, Gabor fields & Marigold signals."""
    from moppet.core.paths import find_mediapipe_face_model
    from moppet.ingest.normalize import (
        InputValidationError,
        evaluate_view_quality,
        summarize_pack_consistency,
        validate_image_integrity,
    )

    if mediapipe_model is None:
        mediapipe_model = find_mediapipe_face_model()

    refs_path = Path(refs_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    if not refs_path.exists() or not refs_path.is_dir():
        raise InputValidationError("ERR_REFS_DIR_MISSING", f"Reference directory does not exist: {refs_path}")

    img_files = sorted(p for p in refs_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    # Respect pack.json ignored_duplicates & palette image exclusion if present
    pack_json = refs_path / "pack.json"
    ignored_names: set[str] = set()
    if pack_json.is_file():
        try:
            pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))
            for dup in pack_meta.get("ignored_duplicates", []):
                ignored_names.add(str(dup).lower())
            if pack_meta.get("palette"):
                ignored_names.add(Path(str(pack_meta["palette"])).with_suffix(".png").name.lower())
        except Exception:
            pass
    img_files = [
        p for p in img_files
        if p.name.lower() not in ignored_names and "palette" not in p.stem.lower()
    ]
    if not img_files:
        raise InputValidationError("ERR_NO_IMAGES", f"No reference images found in {refs_path}")

    views: list[ReferenceView] = []
    views_cache: list[tuple[ReferenceView, np.ndarray, dict[str, np.ndarray]]] = []
    prediction_keys: dict[bool, str | None] = {}
    marigold_pending: list[tuple[int, str, np.ndarray, Path]] = []
    warnings: list[str] = []
    shared_skin_lab: np.ndarray | None = None
    view_quality_reports = []
    views_lm_map: dict[str, np.ndarray] = {}
    views_vis_map: dict[str, np.ndarray] = {}
    norm_views_list: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    face_crops_list: list[tuple[str, np.ndarray]] = []

    seen_vdirs: set[str] = set()
    for img_file in img_files:
        kind = classify_view_kind(img_file.stem)
        detail = _non_eye_detail(img_file.stem)
        img_rgb, img_sha256, init_flags = validate_image_integrity(img_file, min_dim=min_image_dim)
        h, w = img_rgb.shape[:2]

        # W-436: Guarantee unique ingest folder per reference file even when two stems sanitize identically (e.g. front.png & front.jpg)
        base_dir_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", img_file.stem)
        if base_dir_name in seen_vdirs:
            import hashlib as _hashlib
            h_suf = _hashlib.sha1(img_file.name.encode("utf-8")).hexdigest()[:6]
            base_dir_name = f"{base_dir_name}_{h_suf}"
        seen_vdirs.add(base_dir_name)
        v_dir = out_path / base_dir_name
        v_dir.mkdir(parents=True, exist_ok=True)

        # A false landmark hit on a labelled texture plate must not create a pose.
        lm_pts, lm_backend = (None, "none") if detail else _detect_landmarks_view(img_file, mediapipe_model)
        lm_path = None
        if lm_pts is not None:
            lm_path = str(v_dir / "landmarks.npy")
            np.save(lm_path, lm_pts)

        # Facing direction from the image itself: the file name only says "profile"/"45", not which way the subject turned.
        # MediaPipe nose tip (landmark 1) vs the mean x of the 468 face landmarks: nose to the image right => "right" kind, else "left".
        if lm_pts is not None and len(lm_pts) >= 468 and "eye" not in img_file.stem.lower() and (kind.startswith("profile") or kind in ("three_quarter_left", "three_quarter_right")):
            dx = float(np.asarray(lm_pts)[1, 0] - np.asarray(lm_pts)[:468, 0].mean())
            if abs(dx) > 3.0:
                side = "right" if dx > 0 else "left"
                new_kind = ("profile_" if kind.startswith("profile") else "three_quarter_") + side
                if new_kind != kind:
                    warnings.append(f"{img_file.name}: facing {side} by landmarks, kind {kind} -> {new_kind}")
                    kind = new_kind
        # Unnamed images (scene photos, "closeup of X"): classify from the face itself. A face spanning >=18% of the image height is a head close-up
        # (front, or three-quarter if the nose is off-centre by more than 12% of the face width); a smaller face means a full-body view of a front-facing figure.
        if kind == "unknown" and lm_pts is not None and len(lm_pts) >= 468:
            _fp = np.asarray(lm_pts, dtype=np.float64)[:468]; _fh = (_fp[:, 1].max() - _fp[:, 1].min()) / float(h); _fw = max(_fp[:, 0].max() - _fp[:, 0].min(), 1.0)
            _off = (np.asarray(lm_pts)[1, 0] - _fp[:, 0].mean()) / _fw
            if _fh >= 0.18:
                new_kind = "front" if abs(_off) < 0.12 else ("three_quarter_right" if _off > 0 else "three_quarter_left")
            else:
                new_kind = "body_front"
            warnings.append(f"{img_file.name}: unnamed view classified from face size {_fh:.2f} / offset {_off:+.2f}: kind unknown -> {new_kind}")
            kind = new_kind
        masks = _try_sam2_segment(img_rgb, kind, lm_pts) or _segment_heuristic(
            img_rgb, kind, lm_pts, shared_skin_lab=shared_skin_lab
        )
        try:      # studio-matte refinement (DINOv2 features + GrabCut, Apache-2.0): carves cast-shadow/cyclorama clouds out of the foreground
            from moppet.stages.matte import refine_foreground
            _fg = refine_foreground(img_rgb, masks["head_silhouette"])
            if _fg is not None and _fg.shape == masks["head_silhouette"].shape and (_fg > 127).sum() > 0.5 * (masks["head_silhouette"] > 127).sum() * 0.3:
                masks["head_silhouette"] = _fg
                for _k in ("skin", "hair", "shirt"):
                    if _k in masks: masks[_k] = (masks[_k] * (_fg > 127)).astype(masks[_k].dtype)
        except Exception as _e:
            warnings.append(f"{img_file.name}: matte refinement skipped ({type(_e).__name__}: {_e})")
        if shared_skin_lab is None and kind == "front" and "_skin_lab" in masks:
            shared_skin_lab = masks["_skin_lab"]
        masks_dir = v_dir / "masks"
        masks_dir.mkdir(exist_ok=True)
        for mname, marr in masks.items():
            if mname.startswith("_"):
                continue
            cv2.imwrite(str(masks_dir / f"{mname}.png"), marr)

        # Gabor hair orientation field on views that contain hair
        gabor_path = None
        if not detail and kind != "eye_closeup" and (masks["hair"] > 127).sum() > 250:
            tangent, coh, part_score = compute_gabor_orientation_field(img_rgb, masks["hair"] / 255.0)
            gabor_file = v_dir / "gabor_hair.npz"
            np.savez_compressed(gabor_file, tangent=tangent, coherence=coh, part_score=part_score)
            gabor_path = str(gabor_file)

        # Marigold Normals & IID Appearance (for face/head views; validate sidecar so CPU fallbacks never masquerade as GPU maps; W-110)
        normal_path = iid_alb_path = iid_rgh_path = None
        if kind in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right", "back"):
            np_f = v_dir / "normal.npy"
            ia_f = v_dir / "iid_albedo.npy"
            ir_f = v_dir / "iid_roughness.npy"
            backend, _ = _check_marigold_cache(v_dir, img_sha256, w, h, prediction_keys)
            if backend and (not use_gpu_marigold or backend == _MARIGOLD_BACKEND):
                normal_path, iid_alb_path, iid_rgh_path = str(np_f), str(ia_f), str(ir_f)
                if backend != _MARIGOLD_BACKEND:
                    warnings.append(f"{img_file.name}: used cached {backend}")
            else:
                # Queue for two-pass batched Marigold after DINOv2 matte finishes (W-206 + W-308)
                marigold_pending.append((len(views), img_file.name, img_rgb, v_dir))

        lm_vis_path = eyelid_lm_path = profile_lm_path = None
        est_yaw_deg: float | None = None
        eyelid_only_mp = False
        try:
            from moppet.ingest.face_landmarks_v2 import (
                MEDIAPIPE_EYELID_INDICES,
                compute_landmark_visibility,
                estimate_head_yaw_deg,
            )
            if lm_pts is not None and len(lm_pts) >= 468:
                est_yaw_deg = float(estimate_head_yaw_deg(lm_pts, view_kind=kind))
                vis = compute_landmark_visibility(lm_pts, est_yaw_deg, view_kind=kind)
                lm_vis_path = str(v_dir / "landmark_visibility.npy")
                np.save(lm_vis_path, vis)
                el_idx = [idx for idx in MEDIAPIPE_EYELID_INDICES if idx < len(lm_pts)]
                eyelid_lm_path = str(v_dir / "eyelid_landmarks.npy")
                np.save(eyelid_lm_path, lm_pts[el_idx])
            if kind in ("profile_left", "profile_right"):
                foreground = masks["head_silhouette"] > 127
                bounds = _profile_face_bounds(foreground, lm_pts)
                if bounds is None:
                    warnings.append(f"{img_file.name}: profile silhouette lacks reliable head bounds")
                else:
                    side = "left" if kind == "profile_left" else "right"
                    prof_lms, jaw_issue = _profile_outline(foreground, bounds, lm_pts, side)
                    if jaw_issue:
                        init_flags.append("PROFILE_JAW_APPROXIMATED")
                        warnings.append(f"{img_file.name}: profile jaw estimated from silhouette ({jaw_issue})")
                    if prof_lms:
                        profile_lm_path = str(v_dir / "profile_landmarks.json")
                        Path(profile_lm_path).write_text(
                            json.dumps({k: [float(v[0]), float(v[1])] for k, v in prof_lms.items()}, indent=2),
                            encoding="utf-8",
                        )
        except (ValueError, cv2.error) as exc:
            warnings.append(f"{img_file.name}: anatomical landmark extraction failed ({exc})")

        if kind in ("profile_left", "profile_right") and profile_lm_path is None:
            init_flags.append("PROFILE_CONTOUR_UNRESOLVED")

        # G01: per-view quality validation, anatomical region masks, exposure-normalized matching copy, & confidence map
        vq_rep, reg_masks, conf_map, norm_rgb, norm_meta = evaluate_view_quality(
            img_file,
            img_rgb,
            img_sha256,
            kind,
            masks,
            lm_pts,
            mediapipe_model=mediapipe_model,
            initial_flags=init_flags,
        )
        for rm_name, rm_arr in reg_masks.items():
            cv2.imwrite(str(masks_dir / f"{rm_name}.png"), rm_arr)
        norm_match_path = v_dir / "normalized_match.png"
        Image.fromarray(norm_rgb).save(norm_match_path)
        (v_dir / "normalization_meta.json").write_text(json.dumps(norm_meta, indent=2), encoding="utf-8")
        conf_npy_path = v_dir / "confidence.npy"
        np.save(str(conf_npy_path), conf_map)
        cv2.imwrite(str(v_dir / "confidence.png"), np.clip(conf_map * 255.0, 0, 255).astype(np.uint8))

        view_quality_reports.append(vq_rep)
        if lm_pts is not None:
            views_lm_map[img_file.stem] = lm_pts
            if lm_vis_path and Path(lm_vis_path).exists():
                views_vis_map[img_file.stem] = np.load(lm_vis_path)
        norm_views_list.append((img_file.stem, norm_rgb, reg_masks))
        if kind in ("front", "three_quarter_left", "three_quarter_right") and (reg_masks["face"] > 127).sum() > 256:
            ys_f, xs_f = np.nonzero(reg_masks["face"] > 127)
            pad = max(8, int(0.15 * max(ys_f.max() - ys_f.min(), xs_f.max() - xs_f.min())))
            y0, y1 = max(0, int(ys_f.min()) - pad), min(h, int(ys_f.max()) + pad)
            x0, x1 = max(0, int(xs_f.min()) - pad), min(w, int(xs_f.max()) + pad)
            face_crops_list.append((img_file.stem, img_rgb[y0:y1, x0:x1]))
        for fl in vq_rep.uncertainty_flags:
            warnings.append(f"{img_file.name}: {fl}")

        rv = ReferenceView(
            name=img_file.stem,
            kind=kind,
            image_path=str(img_file),
            width=w,
            height=h,
            landmarks_path=lm_path,
            landmark_visibility_path=lm_vis_path,
            eyelid_landmarks_path=eyelid_lm_path,
            profile_landmarks_path=profile_lm_path,
            estimated_yaw_deg=est_yaw_deg,
            landmark_backend=lm_backend,
            eyelid_only_mediapipe=eyelid_only_mp,
            masks_dir=str(masks_dir),
            normal_path=normal_path,
            iid_albedo_path=iid_alb_path,
            iid_roughness_path=iid_rgh_path,
            gabor_path=gabor_path,
            landmark_count=int(len(lm_pts)) if lm_pts is not None else 0,
            has_face=(lm_pts is not None) or (kind in ("front", "three_quarter_left", "three_quarter_right")),
            source_sha256=img_sha256,
            normalized_match_path=str(norm_match_path),
            confidence_map_path=str(conf_npy_path),
            estimated_camera=vq_rep.estimated_camera,
            head_pose_deg=vq_rep.head_pose_deg,
            iod_px=vq_rep.iod_px,
            uncertainty_flags=vq_rep.uncertainty_flags,
            observed_regions=vq_rep.observed_regions,
            inferred_regions=vq_rep.inferred_regions,
        )
        views.append(rv)
        views_cache.append((rv, img_rgb, masks))

    # W-206 + W-308: Release resident DINOv2 once, then run two-pass Marigold across all uncached head views
    if marigold_pending:
        try:
            from moppet.stages.matte import release_dinov2
            release_dinov2()
        except Exception:
            pass
        batch_out = _extract_marigold_batch_or_fallback(
            [item[2] for item in marigold_pending],
            use_gpu_marigold=use_gpu_marigold,
            gpu_policy=gpu_policy,
        )
        for (v_idx, fname, img_arr, v_dir_p), (n_map, alb_map, rgh_map, m_backend) in zip(
            marigold_pending, batch_out, strict=True
        ):
            mh, mw = img_arr.shape[:2]
            for data, shape in ((n_map, (mh, mw, 3)), (alb_map, (mh, mw, 3)), (rgh_map, (mh, mw))):
                if data.shape != shape or data.dtype != np.float32 or not np.isfinite(data).all():
                    raise ValueError(f"{fname}: invalid {m_backend} map, expected finite float32 {shape}")
            np_f = v_dir_p / "normal.npy"
            ia_f = v_dir_p / "iid_albedo.npy"
            ir_f = v_dir_p / "iid_roughness.npy"
            meta_f = v_dir_p / "marigold_meta.json"
            np.save(str(np_f), n_map)
            np.save(str(ia_f), alb_map)
            np.save(str(ir_f), rgh_map)
            meta_f.write_text(
                json.dumps({"backend": m_backend, "width": int(mw), "height": int(mh)}, indent=2),
                encoding="utf-8",
            )
            # Publish last. An interrupted replacement leaves a digest mismatch on the next read.
            source = views[v_idx].source_sha256
            producer = _prediction_key(m_backend == _MARIGOLD_BACKEND, prediction_keys)
            receipt = v_dir_p / _MARIGOLD_RECEIPT
            if source and producer:
                receipt.write_text(_marigold_fingerprint(v_dir_p, source, producer), encoding="ascii")
            else:
                receipt.unlink(missing_ok=True)
                warnings.append(f"{fname}: cache disabled, unverified model, dependency or source")
            views[v_idx].normal_path = str(np_f)
            views[v_idx].iid_albedo_path = str(ia_f)
            views[v_idx].iid_roughness_path = str(ir_f)
            if m_backend != _MARIGOLD_BACKEND:
                warnings.append(f"{fname}: used {m_backend} (CUDA Marigold unavailable)")

    found_kinds = {v.kind for v in views}
    missing = []
    if "front" not in found_kinds:
        missing.append("front")
    if not ({"three_quarter_left", "three_quarter_right"} & found_kinds):
        missing.append("three_quarter")
    if not ({"profile_left", "profile_right"} & found_kinds):
        missing.append("profile")
    if "back" not in found_kinds:
        missing.append("back")

    palette = _sample_palette(views_cache)

    # Automatic human facial-hair / beard check on the primary front turnaround portrait
    has_beard = False
    beard_score = 0.0
    facial_hair_regions: list[str] = []
    front_candidates = [
        (10 if rv.name.lower().startswith("03-") else 0, rv, img_arr, m_dict)
        for rv, img_arr, m_dict in views_cache
        if rv.kind == "front" and rv.landmarks_path and Path(rv.landmarks_path).exists()
    ]
    if front_candidates:
        _, frv, f_img, f_masks = max(front_candidates, key=lambda x: x[0])
        try:
            f_lm = np.load(frv.landmarks_path)
            has_beard, beard_score, facial_hair_regions = detect_facial_hair(
                f_img, f_lm, skin_mask=f_masks.get("skin")
            )
            if has_beard:
                reg_str = ", ".join(facial_hair_regions)
                warnings.append(
                    f"Facial hair (beard/stubble) detected in [{reg_str}] (score={beard_score:.2f}): "
                    f"beards and eyebrows are hair — schedule dedicated 3D beard/eyebrow hair pass "
                    f"instead of baking facial hair flat onto skin."
                )
        except Exception:
            pass

    # G01 pack-level provenance, input mode & multi-view consistency summary
    auto_cam_gt = Path(cameras_gt_path) if cameras_gt_path else (refs_path.parent / "cameras_gt.json")
    prov = summarize_pack_consistency(
        view_quality_reports,
        views_lm_map,
        views_vis_map,
        norm_views_list,
        face_crops_list,
        cameras_gt_path=auto_cam_gt if auto_cam_gt.exists() else None,
    )
    prov_path = out_path / "source_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    audit = IngestAudit(
        refs_dir=str(refs_path),
        views=views,
        missing_recommended_views=missing,
        warnings=sorted(set(warnings)),
        palette=palette,
        has_beard=has_beard,
        beard_score=beard_score,
        facial_hair_regions=facial_hair_regions,
        input_mode=str(prov["input_mode"]),
        uncertainty_flags=list(prov["uncertainty_flags"]),
        observed_regions=list(prov["observed_regions"]),
        inferred_regions=list(prov["inferred_regions"]),
        provenance_path=str(prov_path),
    )
    save_json(audit, out_path / "audit.json")
    return audit
