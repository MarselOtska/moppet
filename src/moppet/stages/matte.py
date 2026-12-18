"""DINOv2-large + GrabCut semantic foreground matte refinement (Apache-2.0, zero new downloads).

Refines studio-backdrop heuristic silhouettes by carving away cyclorama wall/floor shadow clouds
that fool RGB/polynomial backdrop models, while preserving razor-sharp heuristic edges whenever
the heuristic mask is already clean.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

_MODEL_ID = "facebook/dinov2-large"
_PROC = None
_MODEL = None


def _load_dinov2():
    global _PROC, _MODEL
    if _MODEL is None:
        from transformers import AutoImageProcessor, AutoModel

        _PROC = AutoImageProcessor.from_pretrained(_MODEL_ID, local_files_only=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = AutoModel.from_pretrained(_MODEL_ID, local_files_only=True).eval().to(dev)
    return _PROC, _MODEL


def release_dinov2() -> None:
    """Release cached DINOv2-large matting model from GPU memory (W-308)."""
    global _PROC, _MODEL
    _MODEL = None
    _PROC = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def refine_foreground(img_rgb: np.ndarray, heuristic_mask: np.ndarray) -> np.ndarray:
    """Refine a uint8 (0/255) foreground silhouette mask using cached DINOv2-large + GrabCut.

    Args:
        img_rgb: HxWx3 uint8 RGB image.
        heuristic_mask: HxW uint8 mask (>127 = foreground) from ``ingest._segment_heuristic``.

    Returns:
        HxW uint8 refined foreground mask (0 or 255). Falls back to ``heuristic_mask`` on error.
    """
    h, w = img_rgb.shape[:2]
    heur = heuristic_mask > 127
    if not heur.any() or (~heur).sum() < 64:
        return (heur.astype(np.uint8) * 255)

    try:
        proc, model = _load_dinov2()
    except Exception:
        return (heur.astype(np.uint8) * 255)

    dev = next(model.parameters()).device

    # Preserve aspect ratio in multiples of 14 (max side 518 -> sharp spatial patches, zero aspect distortion)
    sc_d = 518.0 / max(h, w)
    wd = max(14, int(round(w * sc_d / 14.0)) * 14)
    hd = max(14, int(round(h * sc_d / 14.0)) * 14)
    im_d = cv2.resize(img_rgb, (wd, hd), interpolation=cv2.INTER_AREA)
    inp = proc(images=Image.fromarray(im_d), return_tensors="pt", do_resize=False, do_center_crop=False)
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.no_grad():
        out = model(**inp).last_hidden_state[0, 1:]
    gh, gw = hd // 14, wd // 14
    feat = torch.nn.functional.normalize(out, dim=-1).reshape(gh, gw, -1)

    heur_g = cv2.resize(heur.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0

    # Confident BG prototypes: top corners + border strips outside heuristic + outer-quarter heuristic BG
    bg_g = np.zeros((gh, gw), bool)
    bg_g[:2, :3] = True
    bg_g[:2, -3:] = True
    bg_g[:, 0] |= ~heur_g[:, 0]
    bg_g[:, -1] |= ~heur_g[:, -1]
    bg_g[0, :] |= ~heur_g[0, :]
    xx = np.arange(gw)[None, :]
    bg_g |= (~heur_g) & ((xx < gw // 4) | (xx >= (3 * gw) // 4))
    if bg_g.sum() < 8:
        bg_g[:2, :] = True
        bg_g[:, 0] = True
        bg_g[:, -1] = True

    bg_f = feat[torch.tensor(bg_g, device=dev)]
    sim_all = feat.reshape(-1, feat.shape[-1]) @ bg_f.T
    k_top = min(5, bg_f.shape[0])
    bg_sim = sim_all.topk(k_top, dim=1).values.mean(dim=1).reshape(gh, gw).cpu().numpy()

    bg_scores = bg_sim[bg_g]
    bg_p10 = float(np.percentile(bg_scores, 10))

    # Confident FG prototypes: interior heuristic patches furthest from studio backdrop
    fg_cand = heur_g.copy()
    fg_cand[:1, :] = False
    fg_cand[:, :1] = False
    fg_cand[:, -1:] = False
    if fg_cand.sum() >= 6:
        thr_fg = float(np.percentile(bg_sim[fg_cand], 30))
        fg_seed_g = fg_cand & (bg_sim <= min(thr_fg, bg_p10 - 0.12))
        if fg_seed_g.sum() < 4:
            fg_seed_g = fg_cand & (bg_sim <= thr_fg)
        fg_f = feat[torch.tensor(fg_seed_g, device=dev)]
        fg_sim = (
            (feat.reshape(-1, feat.shape[-1]) @ fg_f.T)
            .topk(min(5, fg_f.shape[0]), dim=1)
            .values.mean(dim=1)
            .reshape(gh, gw)
            .cpu()
            .numpy()
        )
    else:
        fg_sim = 1.0 - bg_sim

    margin_g = fg_sim - bg_sim
    margin = cv2.resize(margin_g.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    bgsim_hi = cv2.resize(bg_sim.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    # Measure fraction of heuristic mask that DINOv2 strongly identifies as studio wall/floor shadow.
    # Clean headshots/body shots have <5% (just wispy boundary patches); shadow-leaking cyclorama shots have 20-55%.
    dino_bg = (bgsim_hi > (bg_p10 - 0.05)) & (margin < -0.06)
    leak_frac = float((heur & dino_bg).sum()) / max(int(heur.sum()), 1)
    if leak_frac < 0.08:
        return (heur.astype(np.uint8) * 255)

    # Carve shadow blobs cleanly via GrabCut strictly inside heuristic_mask
    sc = min(1.0, 768.0 / max(h, w))
    ws, hs = int(round(w * sc)), int(round(h * sc))
    im_s = cv2.resize(img_rgb, (ws, hs), interpolation=cv2.INTER_AREA)
    he_s = cv2.resize(heur.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
    mg_s = cv2.resize(margin, (ws, hs), interpolation=cv2.INTER_LINEAR)
    bs_s = cv2.resize(bgsim_hi, (ws, hs), interpolation=cv2.INTER_LINEAR)

    gc = np.full((hs, ws), cv2.GC_BGD, np.uint8)
    gc[he_s] = cv2.GC_PR_BGD
    gc[he_s & ((mg_s > -0.04) | (bs_s < bg_p10 - 0.06))] = cv2.GC_PR_FGD
    gc[he_s & (mg_s > 0.08) & (bs_s < bg_p10 - 0.12)] = cv2.GC_FGD
    gc[he_s & (bs_s > bg_p10 - 0.03) & (mg_s < -0.07)] = cv2.GC_BGD

    if (gc == cv2.GC_FGD).sum() > 20 and (gc == cv2.GC_BGD).sum() > 20:
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(im_s, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        m_s = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) & he_s
    else:
        m_s = he_s & (mg_s > -0.05)

    m_s = m_s.astype(np.uint8)
    m_s = cv2.morphologyEx(m_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Keep largest connected component
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(m_s)
    if n_l > 1:
        lg = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m_s = (lbl == lg).astype(np.uint8)
    # Fill tiny interior pinholes (<0.25% of image area) while keeping real leg/arm background gaps!
    inv = 1 - m_s
    ni, ilbl, ist, _ = cv2.connectedComponentsWithStats(inv)
    border_ids = set(np.unique(np.concatenate([ilbl[0, :], ilbl[-1, :], ilbl[:, 0], ilbl[:, -1]])))
    for cid in range(1, ni):
        if cid not in border_ids and ist[cid, cv2.CC_STAT_AREA] < 0.0025 * hs * ws:
            m_s[ilbl == cid] = 1

    m = (cv2.resize(m_s * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127) & heur
    return (m.astype(np.uint8) * 255)
