"""Marigold V2 (huawei-bayerlab/marigold-v2-0, Apache-2.0) Single-Step Intrinsic Albedo Delighter.

Uses Qwen/Qwen-Image-Edit-2509 (Apache-2.0, 4-bit NF4 transformer + fine-tuned VAE decoder,
zero text encoder via precomputed prompt embeddings) with rank-128 Marigold V2 albedo LoRA
to delight reference portraits into illumination-free, relightable albedo maps (~17 GB VRAM at 1024^2).
"""
from __future__ import annotations

import contextlib
import gc
import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

_MARIGOLD_CACHE: dict[str, Any] | None = None

MARIGOLD_V2_REPO = "huawei-bayerlab/marigold-v2-0"
QWEN_EDIT_REPO = "Qwen/Qwen-Image-Edit-2509"

ALBEDO_EMBED_PREFIX = "qwen_edit_2509_qwen_albedo_rgb_dummy512"
ALBEDO_LORA_TARGETS = [
    "img_in",
    "txt_in",
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.add_q_proj",
    "attn.to_add_out",
    "norm.linear",
    "a_to_out",
    "b_to_out",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
    "ff_a.0",
    "ff_a.2",
    "ff_b.0",
    "ff_b.2",
    "norm_out.linear",
]


def _linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def _srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def _resolve_cached_marigold_v2_paths() -> tuple[Path, Path, Path, Path] | None:
    """Return (qwen_dir, trainables_path, prompt_embeds_path, prompt_mask_path) if cached locally."""
    try:
        from huggingface_hub import snapshot_download

        m2_dir = Path(
            snapshot_download(
                MARIGOLD_V2_REPO,
                local_files_only=True,
                allow_patterns=["albedo/*", "qwen_text_embeddings/*albedo*"],
            )
        )
        qwen_dir = Path(
            snapshot_download(
                QWEN_EDIT_REPO,
                local_files_only=True,
                allow_patterns=["transformer/*", "vae/*", "model_index.json"],
            )
        )
        tr = m2_dir / "albedo" / "trainables.safetensors"
        pe = m2_dir / "qwen_text_embeddings" / f"{ALBEDO_EMBED_PREFIX}_prompt_embeds.pt"
        pm = m2_dir / "qwen_text_embeddings" / f"{ALBEDO_EMBED_PREFIX}_prompt_mask.pt"
        if tr.is_file() and pe.is_file() and pm.is_file() and (qwen_dir / "transformer").is_dir() and (qwen_dir / "vae").is_dir():
            return qwen_dir, tr, pe, pm
    except (OSError, ImportError, ValueError, RuntimeError):
        return None
    return None


def is_marigold_v2_available() -> bool:
    """True when CUDA + bitsandbytes + peft + local cached Marigold V2 albedo & Qwen-Image-Edit weights are ready."""
    if not torch.cuda.is_available():
        return False
    try:
        import bitsandbytes  # noqa: F401
        import peft  # noqa: F401
        from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel  # noqa: F401
    except (ImportError, OSError, RuntimeError):
        return False
    return _resolve_cached_marigold_v2_paths() is not None


def _bnb4bit_to_bf16_linear(bnb_lin: nn.Module) -> nn.Linear:
    from bitsandbytes.functional import dequantize_4bit

    device = next(bnb_lin.parameters()).device
    w = dequantize_4bit(bnb_lin.weight.data, bnb_lin.weight.quant_state)
    lin = nn.Linear(
        in_features=bnb_lin.in_features,
        out_features=bnb_lin.out_features,
        bias=bnb_lin.bias is not None,
        device=device,
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        lin.weight.copy_(w.to(device=device, dtype=torch.bfloat16))
        if bnb_lin.bias is not None:
            lin.bias.copy_(bnb_lin.bias.detach().to(device=device, dtype=torch.bfloat16))
    return lin


def _dequantize_proj_out_to_bf16(transformer: nn.Module) -> None:
    mod = getattr(transformer, "proj_out", None)
    if mod is not None and hasattr(mod, "weight") and hasattr(mod.weight, "quant_state"):
        new_mod = _bnb4bit_to_bf16_linear(mod)
        new_mod.requires_grad_(False)
        transformer.proj_out = new_mod


def _latent_stats(vae: nn.Module, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean, device=ref.device, dtype=ref.dtype)
    std = torch.tensor(vae.config.latents_std, device=ref.device, dtype=ref.dtype)
    return mean.view(shape), (1.0 / std).view(shape)


def unload_marigold_v2_model() -> None:
    """Release any cached Marigold V2 transformer/VAE weights from GPU VRAM."""
    global _MARIGOLD_CACHE
    if _MARIGOLD_CACHE is not None:
        _MARIGOLD_CACHE.clear()
        _MARIGOLD_CACHE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_or_load_marigold_v2_model() -> dict[str, Any]:
    """Load Marigold V2 4-bit NF4 Qwen-Image-Edit-2509 + albedo LoRA once into GPU memory."""
    global _MARIGOLD_CACHE
    if _MARIGOLD_CACHE is not None:
        return _MARIGOLD_CACHE

    resolved = _resolve_cached_marigold_v2_paths()
    if resolved is None:
        raise FileNotFoundError("Marigold V2 albedo weights or Qwen-Image-Edit-2509 not found in local HF cache")
    qwen_dir, trainables_path, prompt_embeds_path, prompt_mask_path = resolved

    from diffusers import (
        AutoencoderKLQwenImage,
        QwenImageTransformer2DModel,
    )
    from diffusers import (
        BitsAndBytesConfig as DiffusersBitsAndBytesConfig,
    )
    from peft import LoraConfig
    from safetensors.torch import load_file

    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"[marigold_v2] Loading Apache-2.0 Marigold V2 Albedo (4-bit NF4 Qwen-Image-Edit-2509) on {device}...", flush=True)
    vae = AutoencoderKLQwenImage.from_pretrained(
        str(qwen_dir),
        subfolder="vae",
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device=device, dtype=dtype)
    vae.requires_grad_(False)

    quant_cfg = DiffusersBitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["transformer_blocks.0.img_mod"],
    )
    transformer = QwenImageTransformer2DModel.from_pretrained(
        str(qwen_dir),
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=dtype,
        quantization_config=quant_cfg,
    )
    transformer.requires_grad_(False)
    _dequantize_proj_out_to_bf16(transformer)

    lora_cfg = LoraConfig(
        r=128,
        lora_alpha=128,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=ALBEDO_LORA_TARGETS,
    )
    transformer.add_adapter(lora_cfg)

    sd = load_file(str(trainables_path), device="cpu")
    by_comp: dict[str, dict[str, torch.Tensor]] = {"Diffuser": {}, "VAE": {}}
    for k, v in sd.items():
        if "." not in k:
            continue
        comp, rest = k.split(".", 1)
        if comp in by_comp:
            by_comp[comp][rest] = v
    del sd

    _m_d, u_d = transformer.load_state_dict(by_comp["Diffuser"], strict=False)
    _m_v, u_v = vae.load_state_dict(by_comp["VAE"], strict=False)
    # Ensure all non-quantized params (skipped img_mod, LoRA adapters, proj_out) match bfloat16 on CUDA
    for p in transformer.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(device=device, dtype=dtype)
        elif p.device != device:
            p.data = p.data.to(device=device)
    print(
        f"[marigold_v2] Loaded trainables: Diffuser({len(by_comp['Diffuser'])} keys, unexp={len(u_d)}) "
        f"VAE({len(by_comp['VAE'])} keys, unexp={len(u_v)})",
        flush=True,
    )
    del by_comp

    transformer.eval()
    vae.eval()

    prompt_embeds = torch.load(str(prompt_embeds_path), map_location="cpu", weights_only=False).contiguous()
    prompt_mask = torch.load(str(prompt_mask_path), map_location="cpu", weights_only=False).contiguous()
    if prompt_mask.dtype != torch.bool:
        prompt_mask = prompt_mask > 0
    prompt_embeds = prompt_embeds[:1].to(device=device, dtype=dtype)
    prompt_mask = prompt_mask[:1].to(device=device, dtype=torch.bool)
    txt_seq_lens = prompt_mask.sum(dim=1).tolist()

    temporal_ds = vae.config.get("temperal_downsample", None)
    vae_scale_factor = 2 ** len(temporal_ds) if temporal_ds is not None else 8
    has_txt_seq_lens = "txt_seq_lens" in inspect.signature(transformer.forward).parameters

    _MARIGOLD_CACHE = {
        "device": device,
        "dtype": dtype,
        "vae": vae,
        "transformer": transformer,
        "prompt_embeds": prompt_embeds,
        "prompt_mask": prompt_mask,
        "txt_seq_lens": txt_seq_lens,
        "vae_scale_factor": vae_scale_factor,
        "has_txt_seq_lens": has_txt_seq_lens,
    }
    return _MARIGOLD_CACHE


def run_marigold_v2_albedo_batch(
    images_rgb_u8: Sequence[np.ndarray],
    *,
    max_side: int = 1024,
    seed: int = 2025,
    preserve_high_freq_detail: float = 0.65,
    keep_loaded: bool = False,
) -> list[np.ndarray]:
    """Run Apache-2.0 Marigold V2 single-step albedo delighting on a batch of RGB uint8/float images.

    Returns list of float32 sRGB delighted albedo arrays `(H, W, 3)` in `[0, 1]` matching each input's
    exact original resolution. Preserves crisp pore/freckle micro-detail by combining Marigold V2's
    delighted low-to-mid illumination field with optional high-frequency texture transfer.

    Set `keep_loaded=True` when delighting many subjects sequentially, then call
    `unload_marigold_v2_model()` before spawning downstream GPU tools (e.g. Blender OptiX).
    """
    from diffusers import QwenImageEditPipeline

    bundle = _get_or_load_marigold_v2_model()
    device = bundle["device"]
    dtype = bundle["dtype"]
    vae = bundle["vae"]
    transformer = bundle["transformer"]
    prompt_embeds = bundle["prompt_embeds"]
    prompt_mask = bundle["prompt_mask"]
    txt_seq_lens = bundle["txt_seq_lens"]
    vae_scale_factor = bundle["vae_scale_factor"]
    has_txt_seq_lens = bundle["has_txt_seq_lens"]

    outputs: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for idx, img_in in enumerate(images_rgb_u8):
                arr = np.asarray(img_in)
                if arr.dtype == np.uint8:
                    src_f = arr.astype(np.float32) / 255.0
                else:
                    src_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
                orig_h, orig_w = src_f.shape[:2]

                # Scale down if > max_side, and pad/resize to exact multiple of 16
                scale = min(1.0, float(max_side) / float(max(orig_h, orig_w)))
                nh = max(16, round((orig_h * scale) / 16.0) * 16)
                nw = max(16, round((orig_w * scale) / 16.0) * 16)
                rs = cv2.resize(src_f, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)

                # Input tensor in [-1, 1], shape [1, 3, H, W]
                rgb_norm = torch.from_numpy(rs.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=dtype) * 2.0 - 1.0

                gen = torch.Generator(device=device).manual_seed(seed + idx)
                # Use mode/mean of latent dist for deterministic crispness (or seeded sample matching infer.py)
                lat_raw = vae.encode(rgb_norm.unsqueeze(2)).latent_dist.sample(generator=gen)
                mean, std_inv = _latent_stats(vae, lat_raw)
                lat_norm = (lat_raw - mean) * std_inv  # [1, C, 1, H_l, W_l]

                lat_4d = lat_norm[:, :, 0]
                b_sz, c_ch, h_l, w_l = lat_4d.shape
                packed = QwenImageEditPipeline._pack_latents(
                    lat_4d, batch_size=b_sz, num_channels_latents=c_ch, height=h_l, width=w_l
                ).to(dtype)

                # Fixed rectified-flow single step t = 0.499
                timestep = torch.full((b_sz,), 499.0, device=device, dtype=dtype) / 1000.0
                img_shapes = [[(1, h_l // 2, w_l // 2)]] * b_sz
                cache_ctx = transformer.cache_context("cond") if hasattr(transformer, "cache_context") else contextlib.nullcontext()
                fwd_kwargs: dict[str, object] = {
                    "hidden_states": packed,
                    "timestep": timestep,
                    "encoder_hidden_states": prompt_embeds,
                    "encoder_hidden_states_mask": prompt_mask,
                    "img_shapes": img_shapes,
                    "guidance": None,
                    "return_dict": False,
                }
                if has_txt_seq_lens:
                    fwd_kwargs["txt_seq_lens"] = txt_seq_lens
                with cache_ctx, torch.amp.autocast("cuda", dtype=dtype):
                    pred_packed = transformer(**fwd_kwargs)[0]

                pred_unpacked = QwenImageEditPipeline._unpack_latents(
                    pred_packed,
                    height=h_l * vae_scale_factor,
                    width=w_l * vae_scale_factor,
                    vae_scale_factor=vae_scale_factor,
                )
                # predict_vel=True -> x_0 = x_t - v_pred
                lat_out = lat_norm.to(vae.dtype) - pred_unpacked.to(vae.dtype)
                lat_dec = lat_out / std_inv + mean
                decoded = vae.decode(lat_dec).sample[:, :, 0]  # [1, 3, nh, nw] in [-1, 1]

                # Marigold V2 albedo outputs linear RGB in [0, 1] -> convert to sRGB [0, 1]
                albedo_lin = torch.clamp((decoded[0].float() + 1.0) * 0.5, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                albedo_srgb = _linear_to_srgb_np(albedo_lin)

                if (nh, nw) != (orig_h, orig_w):
                    albedo_srgb = cv2.resize(albedo_srgb, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

                # Optional high-frequency pore/freckle transfer so VAE decode never softens razor-sharp skin pores!
                if preserve_high_freq_detail > 1e-4:
                    sig_hf = max(2.0, min(orig_h, orig_w) / 280.0)
                    src_lin = _srgb_to_linear_np(src_f)
                    src_lp = cv2.GaussianBlur(src_lin, (0, 0), sigmaX=sig_hf)
                    hf_ratio = np.clip(src_lin / np.maximum(src_lp, 0.03), 0.72, 1.35)
                    alb_l2 = _srgb_to_linear_np(albedo_srgb)
                    alb_lp = cv2.GaussianBlur(alb_l2, (0, 0), sigmaX=sig_hf)
                    hf_blend = alb_l2 * (1.0 - preserve_high_freq_detail) + (alb_lp * hf_ratio) * preserve_high_freq_detail
                    albedo_srgb = _linear_to_srgb_np(np.clip(hf_blend, 0.0, 1.0))

                outputs.append(np.clip(albedo_srgb, 0.0, 1.0).astype(np.float32))
                print(f"[marigold_v2] Delighted view {idx + 1}/{len(images_rgb_u8)} ({orig_w}x{orig_h} -> net {nw}x{nh})", flush=True)
    finally:
        if not keep_loaded:
            unload_marigold_v2_model()

    return outputs
