"""4x Skin Super-Resolution & Micro-Pore PBR Map Synthesis (`pbr_synth.py`).

Clean-room Subsystem 5b implementation:
- `upscale_skin_4x`: optional local MIT/Apache-2.0 SwinIR / DAT / SPAN 4x ONNX or TorchScript
  upscaler hook (strictly local model path; never forces downloads) with a clean deterministic
  2-stage edge-preserving Lanczos4 + bilateral micro-contrast 4x fallback.
- `synthesize_micro_pbr_from_albedo`: extracts multi-scale Gabor + isotropic skin-pore
  micro-normals from an sRGB skin albedo map, RNM-blends onto an optional macro normal map
  (`moppet.skin.rust_ops.rnm_blend_fast`), and derives micro-cavity & specular roughness maps.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from moppet.skin.rust_ops import rnm_blend_fast


def _to_float_rgb(img: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")
    is_u8 = arr.dtype == np.uint8
    f = (arr[:, :, :3].astype(np.float32) / 255.0) if is_u8 else np.clip(arr[:, :, :3].astype(np.float32), 0.0, 1.0)
    return np.ascontiguousarray(f, dtype=np.float32), is_u8


def _from_float_rgb(img_f: np.ndarray, to_uint8: bool) -> np.ndarray:
    clamped = np.clip(np.nan_to_num(img_f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    if to_uint8:
        return np.round(clamped * 255.0).astype(np.uint8)
    return clamped


def _run_local_onnx_upscaler(img_f: np.ndarray, model_path: Path) -> np.ndarray | None:
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        chw = np.transpose(img_f, (2, 0, 1))[None, ...].astype(np.float32)
        out = sess.run(None, {inp_name: chw})[0]
        if out.ndim == 4 and out.shape[1] == 3:
            hwc = np.transpose(out[0], (1, 2, 0))
            return np.clip(hwc, 0.0, 1.0).astype(np.float32)
    except Exception:
        return None
    return None


def _run_local_torch_upscaler(img_f: np.ndarray, model_path: Path) -> np.ndarray | None:
    try:
        import torch

        model = torch.jit.load(str(model_path), map_location="cpu")
        model.eval()
        chw = torch.from_numpy(np.transpose(img_f, (2, 0, 1))[None, ...].copy())
        with torch.no_grad():
            out = model(chw)
        if isinstance(out, (tuple, list)):
            out = out[0]
        arr = out.detach().cpu().numpy()
        if arr.ndim == 4 and arr.shape[1] == 3:
            hwc = np.transpose(arr[0], (1, 2, 0))
            return np.clip(hwc, 0.0, 1.0).astype(np.float32)
    except Exception:
        return None
    return None


def upscale_skin_4x(
    img_rgb: np.ndarray,
    *,
    backend: str = "auto",
    model_path: str | Path | None = None,
    sharpen_amount: float = 0.35,
) -> np.ndarray:
    """Upscale an `(H, W, 3)` skin texture 4x (`(4H, 4W, 3)`) with edge-preserving pore clarity.

    Args:
        img_rgb: `(H, W, 3)` uint8 `[0, 255]` or float32 `[0, 1]` RGB skin texture.
        backend: `"auto"`, `"onnx"`, `"torch"`, or `"lanczos"`. Local MIT/Apache-2.0
            SwinIR/DAT/SPAN `.onnx` or TorchScript `.pt` models are invoked only when
            `model_path` exists on disk.
        model_path: Optional path to a local 4x super-resolution ONNX or TorchScript file.
        sharpen_amount: Edge-preserving high-frequency detail boost in `[0, 1]` for fallback path.
    """
    img_f, is_u8 = _to_float_rgb(img_rgb)
    h, w, _ = img_f.shape
    target_h, target_w = h * 4, w * 4
    bk = str(backend).strip().lower()

    if model_path is not None and bk in ("auto", "onnx", "torch"):
        mp = Path(model_path)
        if mp.is_file():
            res: np.ndarray | None = None
            if bk == "onnx" or (bk == "auto" and mp.suffix.lower() == ".onnx"):
                res = _run_local_onnx_upscaler(img_f, mp)
            elif bk == "torch" or (bk == "auto" and mp.suffix.lower() in (".pt", ".pth", ".ts")):
                res = _run_local_torch_upscaler(img_f, mp)
            if res is not None and res.shape[:2] == (target_h, target_w):
                return _from_float_rgb(res, is_u8)

    # Deterministic 2-stage Lanczos4 + edge-preserving luminance unsharp detail recovery
    up2 = cv2.resize(img_f, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    up2 = np.clip(up2, 0.0, 1.0).astype(np.float32)
    up4 = cv2.resize(up2, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    up4 = np.clip(up4, 0.0, 1.0).astype(np.float32)

    amt = float(np.clip(sharpen_amount, 0.0, 1.0))
    if amt > 1e-4:
        # Edge-preserving bilateral base suppresses ringing/halos while restoring crisp pore contrast
        base = cv2.bilateralFilter(up4, d=5, sigmaColor=0.06, sigmaSpace=2.5)
        detail = np.clip(up4 - base, -0.12, 0.12)
        up4 = np.clip(up4 + amt * detail, 0.0, 1.0).astype(np.float32)

    return _from_float_rgb(up4, is_u8)


def synthesize_micro_pbr_from_albedo(
    albedo_srgb: np.ndarray,
    macro_normal: np.ndarray | None = None,
    *,
    pore_strength: float = 0.45,
    roughness_base: float = 0.52,
    cavity_strength: float = 0.35,
    force_numpy: bool = False,
) -> dict[str, np.ndarray]:
    """Synthesize skin micro-pore normal, RNM-blended normal, micro-cavity, and roughness from albedo.

    Pipeline:
      1. Extracts perceptual luminance from `albedo_srgb` and separates high-frequency pore &
         micro-crease structure via isotropic DoG bandpass + 4-orientation Gabor filter bank.
      2. Converts the extracted micro-relief height field into unit tangent-space micro-normals.
      3. When `macro_normal` is supplied, RNM-blends micro-normals onto `macro_normal` via
         `moppet.skin.rust_ops.rnm_blend_fast`.
      4. Computes `cavity` in `[0, 1]` (darkened inside micro-pores) and `roughness` in `[0.08, 0.96]`
         (slightly rougher inside micro-cavities, subtly glossier on raised micro-ridges).

    Returns:
        Dict with float32 arrays:
          - `"normal"`: `(H, W, 3)` unit tangent-space normal in `[-1, 1]`
          - `"micro_normal"`: `(H, W, 3)` unit tangent-space pore-only micro-normal in `[-1, 1]`
          - `"roughness"`: `(H, W)` roughness map in `[0, 1]`
          - `"cavity"`: `(H, W)` micro-cavity occlusion map in `[0, 1]`
    """
    alb_f, _ = _to_float_rgb(albedo_srgb)
    h, w, _ = alb_f.shape
    ps = max(float(pore_strength), 0.0)
    r_base = float(np.clip(roughness_base, 0.08, 0.96))
    cav_s = float(np.clip(cavity_strength, 0.0, 1.0))

    # Perceptual luminance
    lum = (0.2126 * alb_f[:, :, 0] + 0.7152 * alb_f[:, :, 1] + 0.0722 * alb_f[:, :, 2]).astype(np.float32)

    # 1. Isotropic Difference-of-Gaussians pore bandpass (isolates pores independent of macro shading)
    blur_fine = cv2.GaussianBlur(lum, (0, 0), sigmaX=0.8)
    blur_mid = cv2.GaussianBlur(lum, (0, 0), sigmaX=3.2)
    dog_pores = blur_fine - blur_mid

    # 2. 4-orientation Gabor micro-crease bank (captures fine skin Langer/micro-fold lines)
    gabor_acc = np.zeros_like(lum, dtype=np.float32)
    for k_ori in range(4):
        theta = k_ori * (np.pi / 4.0)
        kern = cv2.getGaborKernel((9, 9), sigma=1.6, theta=theta, lambd=4.5, gamma=0.65, psi=0.0, ktype=cv2.CV_32F)
        kern -= float(np.mean(kern))
        denom = float(np.sum(np.abs(kern)))
        if denom > 1e-6:
            kern /= denom
        gabor_acc += cv2.filter2D(lum, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT_101)
    gabor_acc *= 0.25

    height_raw = 0.65 * dog_pores + 0.35 * gabor_acc
    std_h = float(np.std(height_raw))
    if std_h > 1e-5:
        height_norm = np.clip(height_raw / (3.0 * std_h), -1.0, 1.0).astype(np.float32)
    else:
        height_norm = np.zeros_like(lum, dtype=np.float32)

    # 3. Tangent-space micro-normal from Sobel gradients of micro-height field
    gx = cv2.Sobel(height_norm, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25
    gy = cv2.Sobel(height_norm, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25
    scale_n = ps * 1.65
    micro_n = np.stack([-gx * scale_n, -gy * scale_n, np.ones_like(gx, dtype=np.float32)], axis=-1)
    micro_n /= np.maximum(np.linalg.norm(micro_n, axis=-1, keepdims=True), 1e-6)
    micro_n = micro_n.astype(np.float32)

    # 4. RNM blend with macro_normal if supplied
    if macro_normal is not None:
        mac = np.asarray(macro_normal, dtype=np.float32)
        if mac.shape != (h, w, 3):
            raise ValueError(f"macro_normal shape {mac.shape} != expected {(h, w, 3)}")
        # Support [0, 1] encoded normal maps gracefully if Z mean is near 1.0 and min >= 0
        if float(mac.min()) >= -1e-4 and float(mac[:, :, 0].mean()) > 0.35 and float(mac[:, :, 1].mean()) > 0.35:
            mac = mac * 2.0 - 1.0
        mac = mac / np.maximum(np.linalg.norm(mac, axis=-1, keepdims=True), 1e-6)
        w_mask = np.full((h, w), min(1.0, ps), dtype=np.float32)
        combined_n = rnm_blend_fast(mac, micro_n, w_mask, force_numpy=force_numpy)
    else:
        combined_n = micro_n.copy()

    # 5. Micro-cavity & specular roughness modulation
    # Pores/creases are negative in `height_norm` -> darken cavity & raise local roughness slightly
    pore_depth = np.clip(-height_norm, 0.0, 1.0)
    ridge_height = np.clip(height_norm, 0.0, 1.0)
    cavity = np.clip(1.0 - cav_s * pore_depth, 0.15, 1.0).astype(np.float32)
    roughness = np.clip(
        r_base + 0.12 * ps * pore_depth - 0.05 * ps * ridge_height,
        0.08,
        0.96,
    ).astype(np.float32)

    disp_f32 = np.clip(0.5 + 0.5 * height_norm, 0.0, 1.0).astype(np.float32)
    disp_u16 = np.round(disp_f32 * 65535.0).astype(np.uint16)

    return {
        "normal": combined_n.astype(np.float32),
        "micro_normal": micro_n.astype(np.float32),
        "roughness": roughness,
        "cavity": cavity,
        "displacement_f32": disp_f32,
        "displacement_u16": disp_u16,
    }


def save_displacement_16bit_png(disp_u16: np.ndarray, path: str | Path) -> Path:
    """Write a lossless 16-bit grayscale PNG displacement map (`32768` = neutral height)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(disp_u16)
    if arr.dtype != np.uint16:
        arr = np.round(np.clip(arr.astype(np.float32), 0.0, 1.0) * 65535.0).astype(np.uint16)
    cv2.imwrite(str(p), arr)
    return p
