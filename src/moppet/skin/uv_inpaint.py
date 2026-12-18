"""UV 10-zone semantic masks & multi-scale Rust / optional Apache-2.0 LaMa UV inpainting."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.skin.rust_ops import uv_dilate, uv_inpaint_multiscale


@dataclass(frozen=True)
class SkinZoneSpec:
    """Per-zone facial skin physical priors for Skin Shader v2 & PBR synthesis."""

    zone_id: int
    name: str
    roughness_mult: float  # multiplied into base roughness (1.0 = neutral, <1 = oilier/moist, >1 = matter)
    sss_mult: float        # multiplied into SSS thickness/scatter
    cavity_weight: float   # anatomical crease/aperture AO weighting
    # Canonical UV anchor ellipses (u, v, ru, rv) in bottom-up glTF UV [0, 1] (top-down row y = 1 - v)
    ellipses: tuple[tuple[float, float, float, float], ...]


# Canonical 10-zone facial semantic map (MPFB2 / humanoid head island layout)
SKIN_ZONES: dict[str, SkinZoneSpec] = {
    "forehead": SkinZoneSpec(
        zone_id=1,
        name="forehead",
        roughness_mult=0.86,
        sss_mult=0.78,
        cavity_weight=0.10,
        ellipses=((0.50, 0.74, 0.16, 0.08),),
    ),
    "cheek": SkinZoneSpec(
        zone_id=2,
        name="cheek",
        roughness_mult=1.08,
        sss_mult=0.96,
        cavity_weight=0.14,
        ellipses=((0.37, 0.52, 0.085, 0.085), (0.63, 0.52, 0.085, 0.085)),
    ),
    "nose": SkinZoneSpec(
        zone_id=3,
        name="nose",
        roughness_mult=0.76,
        sss_mult=1.24,
        cavity_weight=0.58,
        ellipses=((0.50, 0.55, 0.042, 0.075),),
    ),
    "chin": SkinZoneSpec(
        zone_id=4,
        name="chin",
        roughness_mult=0.94,
        sss_mult=0.86,
        cavity_weight=0.22,
        ellipses=((0.50, 0.35, 0.068, 0.052),),
    ),
    "upper_lip": SkinZoneSpec(
        zone_id=5,
        name="upper_lip",
        roughness_mult=0.90,
        sss_mult=1.06,
        cavity_weight=0.28,
        ellipses=((0.50, 0.455, 0.062, 0.026),),
    ),
    "mouth": SkinZoneSpec(
        zone_id=6,
        name="mouth",
        roughness_mult=0.70,
        sss_mult=1.38,
        cavity_weight=0.78,
        ellipses=((0.50, 0.415, 0.064, 0.026),),
    ),
    "ear": SkinZoneSpec(
        zone_id=7,
        name="ear",
        roughness_mult=0.92,
        sss_mult=1.48,
        cavity_weight=0.48,
        ellipses=((0.22, 0.56, 0.048, 0.072), (0.78, 0.56, 0.048, 0.072)),
    ),
    "neck": SkinZoneSpec(
        zone_id=8,
        name="neck",
        roughness_mult=1.06,
        sss_mult=0.82,
        cavity_weight=0.18,
        ellipses=((0.50, 0.22, 0.19, 0.085),),
    ),
    "upper_lid": SkinZoneSpec(
        zone_id=9,
        name="upper_lid",
        roughness_mult=1.14,
        sss_mult=1.18,
        cavity_weight=0.38,
        ellipses=((0.405, 0.635, 0.048, 0.022), (0.595, 0.635, 0.048, 0.022)),
    ),
    "inner_lid": SkinZoneSpec(
        zone_id=10,
        name="inner_lid",
        roughness_mult=0.64,
        sss_mult=1.32,
        cavity_weight=0.84,
        ellipses=((0.445, 0.615, 0.018, 0.014), (0.555, 0.615, 0.018, 0.014)),
    ),
}

ZONE_ORDER: tuple[str, ...] = tuple(SKIN_ZONES.keys())


def _uv_layout_transform(uv_layout: str) -> tuple[float, float, float, float]:
    """Return `(u_offset, v_offset, u_scale, v_scale)` mapping canonical face island into target UV layout."""
    lo = (uv_layout or "mpfb2").strip().lower()
    if lo in ("mpfb2", "mpfb2_hd_v1", "makehuman"):
        # MPFB2 / MakeHuman head island sits centered in upper-half UV space
        return (0.0, 0.0, 1.0, 1.0)
    if lo in ("vitruvian", "vitruvian_cc0", "vitruvian_cc0_v1"):
        # R02 fix: Exact Vitruvian 4-tile UDIM tile-0 head box: u in [0.008..0.742], v in [0.258..0.992]!
        return (0.008, 0.258, 0.734, 0.734)
    return (0.0, 0.0, 1.0, 1.0)


def _raster_soft_ellipses(
    h: int,
    w: int,
    ellipses: tuple[tuple[float, float, float, float], ...],
    layout_xform: tuple[float, float, float, float],
    falloff: float = 0.35,
) -> np.ndarray:
    u_off, v_off, u_sc, v_sc = layout_xform
    uu = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    # Top row y=0 corresponds to glTF V=1.0
    vv = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    out = np.zeros((h, w), dtype=np.float32)
    inner = max(0.05, 1.0 - falloff)
    for cu, cv, ru, rv in ellipses:
        cu_t = cu * u_sc + u_off
        cv_t = cv * v_sc + v_off
        ru_t = max(ru * u_sc, 1e-4)
        rv_t = max(rv * v_sc, 1e-4)
        d = np.sqrt(((uu - cu_t) / ru_t) ** 2 + ((vv - cv_t) / rv_t) ** 2)
        t = np.clip((1.0 - d) / max(1.0 - inner, 1e-4), 0.0, 1.0)
        soft = t * t * (3.0 - 2.0 * t)
        out = np.maximum(out, soft)
    return out


def build_temples_mask(size: int | tuple[int, int], uv_layout: str = "mpfb2") -> np.ndarray:
    """Return soft `[0, 1]` UV mask covering left & right temples (frequently hair-occluded)."""
    h, w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    xf = _uv_layout_transform(uv_layout)
    temple_ellipses = (
        (0.30, 0.69, 0.068, 0.075),
        (0.70, 0.69, 0.068, 0.075),
    )
    return _raster_soft_ellipses(h, w, temple_ellipses, xf, falloff=0.45)


def build_zone_masks_dict(size: int | tuple[int, int], uv_layout: str = "mpfb2") -> dict[str, np.ndarray]:
    """Return dictionary of soft `[0, 1]` float32 masks for all 10 `SKIN_ZONES` plus `temples` and `nails`."""
    h, w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    xf = _uv_layout_transform(uv_layout)
    masks: dict[str, np.ndarray] = {}
    for name, spec in SKIN_ZONES.items():
        masks[name] = _raster_soft_ellipses(h, w, spec.ellipses, xf, falloff=0.38)
    masks["temples"] = build_temples_mask((h, w), uv_layout=uv_layout)
    # Compact nail UV island helper (corner strip for SkinGen nail polish compositing)
    masks["nails"] = _raster_soft_ellipses(h, w, ((0.10, 0.10, 0.065, 0.055),), xf, falloff=0.25)
    return masks


def synthesize_skin_zone_mask(
    size: int | tuple[int, int],
    uv_layout: str = "mpfb2",
    *,
    legacy_zone_rgb: np.ndarray | None = None,
    cavity_uv_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pack 10-zone facial skin priors into an RGBA float32 texture `[H, W, 4]` in `[0, 1]`.

    Channel encoding (consumed directly by Three.js Skin Shader v2):
      - `R`: `roughness_mult * 0.5` (`0.5` = `1.0x` neutral roughness, `<0.5` shinier, `>0.5` matter)
      - `G`: `sss_mult * 0.5`       (`0.5` = `1.0x` neutral scatter, `>0.5` stronger scatter on nose/lips/ears)
      - `B`: `cavity_weight`        (`[0, 1]` localized nostril / lip-gap / inner-lid cavity AO weight)
      - `A`: `zone_id_norm`         (`zone_id / 10.0` in `[0, 1]`, `0.0` = body/unassigned)
    """
    h, w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    masks = build_zone_masks_dict((h, w), uv_layout=uv_layout)

    # Accumulate smooth weighted priors starting from neutral body defaults
    rough_mult = np.ones((h, w), dtype=np.float32)
    sss_mult = np.ones((h, w), dtype=np.float32)
    cav_w = np.full((h, w), 0.08, dtype=np.float32)
    best_w = np.full((h, w), 0.15, dtype=np.float32)
    zone_id = np.zeros((h, w), dtype=np.float32)

    n_zones = float(len(SKIN_ZONES))
    for name in ZONE_ORDER:
        spec = SKIN_ZONES[name]
        wm = masks[name]
        rough_mult = rough_mult * (1.0 - wm) + spec.roughness_mult * wm
        sss_mult = sss_mult * (1.0 - wm) + spec.sss_mult * wm
        cav_w = np.maximum(cav_w, spec.cavity_weight * wm)
        take = wm > best_w
        zone_id = np.where(take, float(spec.zone_id) / n_zones, zone_id)
        best_w = np.where(take, wm, best_w)

    # Fuse vertex-derived legacy RGB zone mask (R=T-zone/nose, G=lips, B=eyelids) if provided by manifest
    if legacy_zone_rgb is not None:
        lz = legacy_zone_rgb.astype(np.float32)
        if lz.shape[:2] != (h, w):
            lz = cv2.resize(lz, (w, h), interpolation=cv2.INTER_LINEAR)
        tzone = np.clip(lz[..., 0], 0.0, 1.0)
        lips = np.clip(lz[..., 1], 0.0, 1.0)
        lids = np.clip(lz[..., 2], 0.0, 1.0)
        rough_mult = rough_mult * (1.0 - 0.35 * tzone) + SKIN_ZONES["nose"].roughness_mult * (0.35 * tzone)
        rough_mult = rough_mult * (1.0 - 0.65 * lips) + SKIN_ZONES["mouth"].roughness_mult * (0.65 * lips)
        rough_mult = rough_mult * (1.0 - 0.45 * lids) + SKIN_ZONES["upper_lid"].roughness_mult * (0.45 * lids)
        sss_mult = np.maximum(sss_mult, 1.0 + 0.35 * lips + 0.22 * tzone + 0.18 * lids)
        cav_w = np.maximum(cav_w, 0.72 * lips + 0.42 * lids + 0.28 * tzone)
        zone_id = np.where(lips > 0.35, SKIN_ZONES["mouth"].zone_id / n_zones, zone_id)
        zone_id = np.where(lids > 0.35, SKIN_ZONES["upper_lid"].zone_id / n_zones, zone_id)

    if cavity_uv_mask is not None:
        cm = cavity_uv_mask.astype(np.float32)
        if cm.shape[:2] != (h, w):
            cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_LINEAR)
        cav_w = np.clip(np.maximum(cav_w, cm), 0.0, 1.0)

    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., 0] = np.clip(rough_mult * 0.5, 0.0, 1.0)
    rgba[..., 1] = np.clip(sss_mult * 0.5, 0.0, 1.0)
    rgba[..., 2] = np.clip(cav_w, 0.0, 1.0)
    rgba[..., 3] = np.clip(zone_id, 0.0, 1.0)
    return rgba


# ---------------------------------------------------------------------------
# Optional Local Apache-2.0 LaMa Model Discovery & Runner
# ---------------------------------------------------------------------------


def find_local_lama_model(lama_model_path: str | Path | None = None) -> Path | None:
    """Locate an optional local Apache-2.0 LaMa ONNX or TorchScript model without downloading."""
    candidates: list[Path] = []
    if lama_model_path:
        candidates.append(Path(lama_model_path))
    env_p = os.environ.get("MOPPET_LAMA_MODEL")
    if env_p:
        candidates.append(Path(env_p))

    root = package_root()
    for base in (root / "shared_models" / "inpaint", root.parent / "shared_models" / "inpaint"):
        if base.is_dir():
            for pat in ("lama*.onnx", "big-lama*.onnx", "lama*.pt", "big-lama*.pt"):
                candidates.extend(sorted(base.glob(pat)))

    for p in candidates:
        if p.is_file():
            return p
    return None


def _run_lama_inpaint(
    uv_rgb: np.ndarray,
    hole_mask: np.ndarray,
    model_path: Path,
) -> np.ndarray | None:
    """Run local Apache-2.0 LaMa ONNX or TorchScript model if runtime is installed; else return None."""
    h, w, _ = uv_rgb.shape
    # Pad to multiple of 8 (LaMa FFC requirement)
    ph = ((h + 7) // 8) * 8
    pw = ((w + 7) // 8) * 8
    img_pad = np.pad(uv_rgb.astype(np.float32), ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect")
    msk_pad = np.pad((hole_mask > 0.5).astype(np.float32), ((0, ph - h), (0, pw - w)), mode="constant")

    img_nchw = np.transpose(img_pad, (2, 0, 1))[None, ...]  # (1, 3, ph, pw)
    msk_nchw = msk_pad[None, None, ...]                     # (1, 1, ph, pw)

    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except Exception:
            return None
        sess = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        if len(in_names) < 2:
            return None
        feed = {in_names[0]: img_nchw, in_names[1]: msk_nchw}
        out_arr = np.asarray(sess.run(None, feed)[0], dtype=np.float32)
    elif suffix in (".pt", ".pth", ".ts"):
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mod = torch.jit.load(str(model_path), map_location=device)
        mod.eval()
        with torch.no_grad():
            t_img = torch.from_numpy(img_nchw).to(device)
            t_msk = torch.from_numpy(msk_nchw).to(device)
            out_t = mod(t_img, t_msk)
            out_arr = out_t.detach().cpu().numpy().astype(np.float32)
    else:
        return None

    if out_arr.ndim == 4 and out_arr.shape[1] == 3:
        out_hwc = np.transpose(out_arr[0], (1, 2, 0))
    elif out_arr.ndim == 4 and out_arr.shape[-1] == 3:
        out_hwc = out_arr[0]
    else:
        return None

    if float(out_hwc.max()) > 1.5:
        out_hwc = out_hwc / 255.0
    return np.clip(out_hwc[:h, :w], 0.0, 1.0).astype(np.float32)


def inpaint_uv_regions(
    uv_rgb: np.ndarray,
    hole_mask: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    backend: Literal["auto", "lama", "rust", "numpy"] = "auto",
    lama_model_path: str | Path | None = None,
    detail_preserve: float = 0.35,
    feather_px: float = 2.0,
    dilate_iterations: int = 6,
) -> np.ndarray:
    """Inpaint occluded UV regions (forehead/temples/ears) with optional local LaMa or fast Rust multi-scale solver.

    Applies seamless boundary feathering and UV island boundary dilation so seams never bleed black/grey borders.
    """
    src = np.clip(np.asarray(uv_rgb, dtype=np.float32), 0.0, 1.0)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"uv_rgb must be (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    hm = np.clip(np.asarray(hole_mask, dtype=np.float32), 0.0, 1.0)
    if hm.shape != (h, w):
        raise ValueError(f"hole_mask shape {hm.shape} != {(h, w)}")
    vm = None if valid_mask is None else np.clip(np.asarray(valid_mask, dtype=np.float32), 0.0, 1.0)

    active_hole = (hm > 0.5) if vm is None else ((hm > 0.5) & (vm > 0.5))
    if not np.any(active_hole):
        out = src.copy()
        if vm is not None and dilate_iterations > 0:
            out = uv_dilate(out, vm, iterations=dilate_iterations, force_numpy=(backend == "numpy"))
        return out

    filled: np.ndarray | None = None
    if backend in ("auto", "lama"):
        model_p = find_local_lama_model(lama_model_path)
        if model_p is not None:
            try:
                filled = _run_lama_inpaint(src, active_hole.astype(np.float32), model_p)
            except Exception:
                if backend == "lama":
                    raise
                filled = None
        elif backend == "lama":
            raise FileNotFoundError("Requested backend='lama', but no local LaMa model was found.")

    if filled is None:
        filled = uv_inpaint_multiscale(
            src,
            active_hole.astype(np.float32),
            valid_mask=vm,
            detail_preserve=detail_preserve,
            force_numpy=(backend == "numpy"),
        )

    # Seamless feather transition across hole boundary (strictly inside valid UV region)
    if feather_px > 0.1 and h >= 8 and w >= 8:
        sigma = float(min(feather_px, max(1.0, min(h, w) / 32.0)))
        hm_f = cv2.GaussianBlur(active_hole.astype(np.float32), (0, 0), sigmaX=sigma)
        # Keep hole interior at full 1.0 while feathering smoothly outward by ~1-2px
        blend_w = np.where(active_hole, 1.0, np.clip(hm_f * 1.4, 0.0, 1.0))
        if vm is not None:
            blend_w = np.where(vm > 0.5, blend_w, 0.0)
        out = src * (1.0 - blend_w[..., None]) + filled * blend_w[..., None]
    else:
        out = np.where(active_hole[..., None], filled, src)

    # Eliminate UV island gutter/seam bleed via multi-pass dilation
    if vm is not None and dilate_iterations > 0:
        out = uv_dilate(out, vm, iterations=dilate_iterations, force_numpy=(backend == "numpy"))

    return np.clip(out, 0.0, 1.0).astype(np.float32)
