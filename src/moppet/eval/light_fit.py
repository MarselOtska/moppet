"""Linear softbox energy & per-view exposure solver via Blender's AgX LUT + reference backdrop/tee sampling.

Cycles is strictly linear in light energies. Given one scene-linear render per softbox per view plus
Blender's sampled AgX 3D LUT (`render_studio_bald.py --light-basis`), this solver finds non-negative
softbox energy scales and per-view exposure gains minimizing low-pass Lab skin error across all
calibrated turnaround views (excluding hair-shaded skin within 3% of hair on Front/45°/Profile,
keeping Back nape at weight 0.25).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

RIG7 = ["Key", "Fill", "SideKeyR", "Clamshell", "Top", "BackKeyL", "BackKeyR"]


def _srgb_to_linear_scalar(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def estimate_studio_backdrop_and_shirt_linear(
    front_image_path: str | Path,
    front_masks_dir: str | Path | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Estimate linear RGB values for the studio camera backdrop and charcoal tee from the Front reference."""
    bgr = cv2.imread(str(front_image_path))
    if bgr is None:
        return (0.145, 0.139, 0.145), (0.048, 0.047, 0.056)
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    H, W = rgb.shape[:2]

    bg_lin = np.array([0.145, 0.139, 0.145], dtype=np.float32)
    shirt_lin = np.array([0.048, 0.047, 0.056], dtype=np.float32)

    if front_masks_dir is not None:
        md = Path(front_masks_dir)
        fg_p = md / "head_silhouette.png"
        sh_p = md / "shirt.png"
        if fg_p.exists():
            fg = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE)
            if fg is not None:
                if fg.shape[:2] != (H, W):
                    fg = cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST)
                bgm = ~(fg > 127)
                bgm[:, W // 6 : -W // 6] = False
                if int(bgm.sum()) > 500:
                    bg_srgb = np.median(rgb[bgm], axis=0)
                    # Approximate inverse AgX midtone curve (~sRGB^2.2 * 0.88 matches Blender AgX camera background well)
                    bg_lin = np.clip(_srgb_to_linear_scalar(bg_srgb) * 0.92, 0.03, 0.65)
        if sh_p.exists():
            sh = cv2.imread(str(sh_p), cv2.IMREAD_GRAYSCALE)
            if sh is not None:
                if sh.shape[:2] != (H, W):
                    sh = cv2.resize(sh, (W, H), interpolation=cv2.INTER_NEAREST)
                shm = cv2.erode((sh > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                if int(shm.sum()) > 500:
                    sh_srgb = np.median(rgb[shm], axis=0)
                    # Matte cotton under AgX softbox illumination reflects ~1.4x brighter than raw linear albedo
                    shirt_lin = np.clip(_srgb_to_linear_scalar(sh_srgb) * 0.68, 0.012, 0.30)

    return tuple(round(float(x), 4) for x in bg_lin), tuple(round(float(x), 4) for x in shirt_lin)


def solve_studio_lights(
    view_specs: dict[str, dict[str, Any]],
    light_basis_dir: str | Path,
    studio_out_dir: str | Path,
    *,
    init_light_scale: dict[str, float] | None = None,
    init_view_gain: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Solve 7-light softbox energy scales and per-view exposure gains via Blender's AgX LUT.

    `view_specs` maps `view_name -> {"image_path", "masks_dir", "kind"}`.
    Returns `{"light_scale": {...}, "view_light_gain": {...}, "predicted_views": {...}, "mean_dE_medians": ...}`.
    """
    LB = Path(light_basis_dir)
    OUT = Path(studio_out_dir)

    meta = json.loads((LB / "agx_lut.json").read_text(encoding="utf-8"))
    N, lo2, hi2 = int(meta["N"]), float(meta["log2_lo"]), float(meta["log2_hi"])
    lut_raw = cv2.imread(str(LB / "agx_lut.png"), cv2.IMREAD_UNCHANGED)
    if lut_raw is None:
        raise FileNotFoundError(f"Missing AgX LUT at {LB / 'agx_lut.png'}")
    lut = lut_raw[..., :3][..., ::-1].astype(np.float32) / 65535.0
    lut = lut.reshape(N, N, N, 3)

    def _agx(lin: np.ndarray) -> np.ndarray:
        t = (np.log2(np.clip(lin, 2.0 ** lo2, 2.0 ** hi2)) - lo2) / (hi2 - lo2) * (N - 1)
        return np.stack([map_coordinates(lut[..., c], t.T, order=1, mode="nearest") for c in range(3)], axis=-1)

    def _lab(srgb: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(np.ascontiguousarray(srgb, dtype=np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)

    SRC = RIG7 + ["World"]
    NL = len(RIG7)

    front_name = next((vn for vn, sp in view_specs.items() if sp.get("kind") == "front"), next(iter(view_specs)))
    data: dict[str, dict[str, Any]] = {}
    for vn, sp in view_specs.items():
        if not all((LB / f"{vn}__{s}.npy").exists() for s in SRC):
            continue
        oid_p = OUT / f"bare_objid_{vn}.npy"
        if not oid_p.exists():
            continue
        B = np.stack([np.load(LB / f"{vn}__{s}.npy") for s in SRC], axis=0)
        h, w = B.shape[1:3]
        ref_bgr = cv2.imread(str(sp["image_path"]))
        md = Path(sp["masks_dir"])
        sk_raw = cv2.imread(str(md / "skin.png"), cv2.IMREAD_GRAYSCALE)
        if ref_bgr is None or sk_raw is None:
            continue
        ref = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
        skin = cv2.resize(sk_raw, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        oid = cv2.resize(np.load(oid_p), (w, h), interpolation=cv2.INTER_NEAREST)

        is_back = sp.get("kind") == "back"
        hr_p = md / "hair.png"
        if (not is_back) and hr_p.exists():
            hr_raw = cv2.imread(str(hr_p), cv2.IMREAD_GRAYSCALE)
            hair = (cv2.resize(hr_raw, (w, h), interpolation=cv2.INTER_NEAREST) > 127) if hr_raw is not None else np.zeros((h, w), dtype=bool)
            r_h = max(3, int(round(0.03 * w)))
            near_hair = cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_h + 1, 2 * r_h + 1))) > 0
        else:
            near_hair = np.zeros((h, w), dtype=bool)

        m = cv2.erode((skin & (oid == 1) & (~near_hair)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(m.sum()) < 120:
            continue
        mf = m.astype(np.float32)
        sig = float(w) / 64.0
        den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sig), 1e-4)

        def _blur(im: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(im * mf[..., None], (0, 0), sig) / den[..., None]

        Bl = np.stack([_blur(b) for b in B], axis=0)[:, m]
        data[vn] = {
            "B": Bl,
            "ref": _lab(_blur(ref)[m]),
            "w": 0.25 if is_back else 1.0,
            "is_back": is_back,
        }

    if not data:
        return {"skipped": True, "reason": "no_valid_light_basis_views"}

    GV = [vn for vn in data if vn != front_name]

    def _hsv_sat_lin(lin: np.ndarray, sat: float) -> np.ndarray:
        """Exact Blender ShaderNodeHueSaturation (Hue=0.5, Value=1.0) on linear RGB."""
        lin_p = np.maximum(lin, 0.0)
        mx = np.max(lin_p, axis=-1, keepdims=True)
        # In HSV, scaling S by `sat` maps c -> mx - sat * (mx - c) = mx * (1 - sat) + c * sat
        return np.maximum(mx * (1.0 - sat) + lin_p * sat, 0.0)

    def _predict(vn: str, e: np.ndarray) -> np.ndarray:
        ee = np.array(e[: NL + 1], dtype=np.float64)
        sat_v = float(e[NL + 1])
        if vn in GV and len(e) > NL + 2:
            ee[:NL] *= e[NL + 2 + GV.index(vn)]
        lin = np.tensordot(ee, data[vn]["B"], axes=1)
        return _lab(_agx(_hsv_sat_lin(lin, sat_v)))

    def _resid(e: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [(np.sqrt(d["w"] / max(len(d["ref"]), 1)) * (_predict(vn, e) - d["ref"])).ravel() for vn, d in data.items()]
        )

    hi7 = [4.0, 3.0, 3.0, 8.0, 3.0, 2.0, 2.0]
    # Free params: [7 softbox scales, skin_sat in (0.85..1.25), per-view gains in (0.6..1.6)]
    hi = np.array(hi7 + [1.25] + [1.6] * len(GV), dtype=np.float64)
    lo = np.array([0.0] * NL + [0.85] + [0.6] * len(GV), dtype=np.float64)

    def _full(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x[:NL], [1.0], x[NL:]])

    cur_l = [float((init_light_scale or {}).get(k, 1.0)) for k in RIG7]
    cur_g = [float((init_view_gain or {}).get(v, 1.0)) for v in GV]
    starts = [
        np.clip(np.array(cur_l + [1.05] + cur_g, dtype=np.float64), lo + 1e-3, hi - 1e-3),
        np.array([1.0] * NL + [1.05] + [1.0] * len(GV), dtype=np.float64),
        np.array([1.5, 0.3, 0.3, 1.0, 0.5, 0.3, 0.3, 1.10] + [1.0] * len(GV), dtype=np.float64),
    ]
    best = None
    for x0 in starts:
        r = least_squares(lambda x: _resid(_full(x)), x0, bounds=(lo, hi), diff_step=1e-2, loss="soft_l1", f_scale=0.08)
        if best is None or float(r.cost) < float(best.cost):
            best = r

    e_opt = _full(best.x)
    light_scale = {k: round(float(x), 3) for k, x in zip(RIG7, e_opt[:NL])}
    skin_sat_opt = round(float(e_opt[NL + 1]), 3)
    view_gain = {v: round(float(x), 3) for v, x in zip(GV, e_opt[NL + 2 :])}

    pred_report: dict[str, Any] = {}
    core_de: list[float] = []
    for vn, d in data.items():
        o = _predict(vn, e_opt)
        r = d["ref"]
        dm = np.median(o, axis=0) - np.median(r, axis=0)
        de_med = float(np.linalg.norm(dm))
        pred_report[vn] = {
            "dE_medians": round(de_med, 2),
            "dLab": [round(float(x), 2) for x in dm],
            "lowpass_med_dE": round(float(np.median(np.linalg.norm(o - r, axis=1))), 2),
        }
        if not d["is_back"]:
            core_de.append(de_med)

    mean_de = round(float(np.mean(core_de)), 2) if core_de else None
    print(
        f"[light_fit] solved scales={light_scale} skin_sat={skin_sat_opt} gains={view_gain} "
        f"-> predicted mean F/45/P dE_medians={mean_de}",
        flush=True,
    )
    return {
        "skipped": False,
        "light_scale": light_scale,
        "skin_sat": skin_sat_opt,
        "view_light_gain": view_gain,
        "predicted_views": pred_report,
        "mean_dE_medians": mean_de,
    }
