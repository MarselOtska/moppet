"""Self-supervised multi-view photo -> CC0 morph weight regressor over frozen DINOv2 embeddings.

Clean-room Subsystem 2b implementation:
- `MorphRegressorNet` (PyTorch `nn.Module`): LayerNorm + Multi-View Attention Pooling over
  frozen Apache-2.0 `facebook/dinov2-large` (`1024-d`) embeddings -> residual MLP predicting
  bounded CC0 parametric morph weights in `[-1, 1]`.
- `SyntheticMorphDatasetSpec`: specification & sampler for local synthetic self-supervised
  training batches over `moppet`'s CC0 morph bank.
- `train_morph_regressor_step`, `predict_morph_weights`, checkpoint save/load (`.pt`), and
  `extract_dinov2_embeddings` (uses locally cached `facebook/dinov2-large` if available, with
  a clean deterministic spatial-DCT projection fallback for offline/CPU unit tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm residual MLP block with GELU activation."""

    def __init__(self, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class MorphRegressorNet(nn.Module):
    """Multi-View Attention Pooling + Residual MLP predicting bounded CC0 morph weights in `[-1, 1]`."""

    def __init__(
        self,
        n_morphs: int,
        *,
        embed_dim: int = 1024,
        hidden_dim: int = 512,
        n_res_blocks: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if n_morphs <= 0:
            raise ValueError(f"n_morphs must be > 0, got {n_morphs}")
        self.embed_dim = int(embed_dim)
        self.n_morphs = int(n_morphs)
        self.hidden_dim = int(hidden_dim)
        self.n_res_blocks = int(n_res_blocks)
        self.dropout_p = float(dropout)

        self.in_norm = nn.LayerNorm(self.embed_dim)
        self.in_proj = nn.Linear(self.embed_dim, self.hidden_dim)

        # Learned multi-view attention scorer over variable numbers of reference views (1..N)
        attn_mid = max(64, self.hidden_dim // 2)
        self.view_attn = nn.Sequential(
            nn.Linear(self.hidden_dim, attn_mid),
            nn.Tanh(),
            nn.Linear(attn_mid, 1),
        )

        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(self.hidden_dim, dropout=self.dropout_p) for _ in range(max(1, self.n_res_blocks))]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_head = nn.Linear(self.hidden_dim, self.n_morphs)

    def forward(
        self,
        embeddings: torch.Tensor,
        view_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict bounded morph weights `(B, n_morphs)` in `[-1, 1]`.

        Args:
            embeddings: `(B, V, embed_dim)` multi-view or `(B, embed_dim)` single-view tensor.
            view_mask: Optional `(B, V)` boolean mask (`True` = valid view, `False` = padded).
        """
        if embeddings.ndim == 2:
            x = embeddings.unsqueeze(1)  # (B, 1, D)
        elif embeddings.ndim == 3:
            x = embeddings
        else:
            raise ValueError(f"Expected embeddings shape (B, D) or (B, V, D), got {tuple(embeddings.shape)}")

        h = F.gelu(self.in_proj(self.in_norm(x)))  # (B, V, H)
        logits = self.view_attn(h).squeeze(-1)  # (B, V)
        if view_mask is not None:
            vm = view_mask.to(device=logits.device, dtype=torch.bool)
            # Ensure at least one view stays unmasked to prevent NaN softmax
            all_false = ~vm.any(dim=-1, keepdim=True)
            vm = torch.where(all_false, torch.ones_like(vm), vm)
            logits = logits.masked_fill(~vm, -1e9)

        attn_w = torch.softmax(logits, dim=-1).unsqueeze(-1)  # (B, V, 1)
        pooled = torch.sum(h * attn_w, dim=1)  # (B, H)

        for blk in self.blocks:
            pooled = blk(pooled)

        return torch.tanh(self.out_head(self.out_norm(pooled)))

    def config_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "n_morphs": self.n_morphs,
            "hidden_dim": self.hidden_dim,
            "n_res_blocks": self.n_res_blocks,
            "dropout": self.dropout_p,
        }


@dataclass
class SyntheticMorphDatasetSpec:
    """Configuration for local self-supervised synthetic morph regression dataset generation."""

    morph_names: list[str]
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    n_samples: int = 50_000
    views_per_sample: tuple[str, ...] = ("front", "three_quarter_left", "three_quarter_right", "profile_right")
    focal_mm_range: tuple[float, float] = (35.0, 105.0)
    yaw_deg_range: tuple[float, float] = (-90.0, 90.0)
    pitch_deg_range: tuple[float, float] = (-15.0, 15.0)
    active_sparsity: float = 0.25
    seed: int = 42

    def sample_random_morph_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample a `(batch_size, n_morphs)` float32 batch of bounded anatomical morph vectors."""
        gen = rng if rng is not None else np.random.default_rng(self.seed)
        n_m = len(self.morph_names)
        lo = np.array([self.bounds.get(n, (-1.0, 1.0))[0] for n in self.morph_names], dtype=np.float32)
        hi = np.array([self.bounds.get(n, (-1.0, 1.0))[1] for n in self.morph_names], dtype=np.float32)

        raw = gen.uniform(lo[None, :], hi[None, :], size=(batch_size, n_m)).astype(np.float32)
        if 0.0 < self.active_sparsity < 1.0:
            active = gen.random((batch_size, n_m)) < self.active_sparsity
            raw = np.where(active, raw, 0.0).astype(np.float32)
        return np.clip(raw, lo[None, :], hi[None, :]).astype(np.float32)


def train_morph_regressor_step(
    model: MorphRegressorNet,
    optimizer: torch.optim.Optimizer,
    embeddings: torch.Tensor | np.ndarray,
    target_weights: torch.Tensor | np.ndarray,
    *,
    view_mask: torch.Tensor | np.ndarray | None = None,
    huber_beta: float = 0.1,
    l2_reg: float = 1e-4,
    max_grad_norm: float = 2.0,
) -> dict[str, float]:
    """Execute one supervised training step on `(embeddings, target_weights)`."""
    model.train()
    device = next(model.parameters()).device

    emb_t = (
        embeddings.to(device=device, dtype=torch.float32)
        if isinstance(embeddings, torch.Tensor)
        else torch.as_tensor(embeddings, dtype=torch.float32, device=device)
    )
    tgt_t = (
        target_weights.to(device=device, dtype=torch.float32)
        if isinstance(target_weights, torch.Tensor)
        else torch.as_tensor(target_weights, dtype=torch.float32, device=device)
    )
    vm_t: torch.Tensor | None = None
    if view_mask is not None:
        vm_t = (
            view_mask.to(device=device, dtype=torch.bool)
            if isinstance(view_mask, torch.Tensor)
            else torch.as_tensor(view_mask, dtype=torch.bool, device=device)
        )

    optimizer.zero_grad(set_to_none=True)
    pred = model(emb_t, view_mask=vm_t)
    loss_data = F.smooth_l1_loss(pred, tgt_t, beta=max(float(huber_beta), 1e-4))
    loss = loss_data + float(l2_reg) * torch.mean(pred * pred)
    loss.backward()

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm))
    optimizer.step()

    with torch.no_grad():
        mae = float(torch.mean(torch.abs(pred - tgt_t)).item())

    return {
        "loss": float(loss.item()),
        "data_loss": float(loss_data.item()),
        "mae": mae,
        "grad_norm": grad_norm,
    }


def predict_morph_weights(
    image_embeddings: torch.Tensor | np.ndarray,
    model: MorphRegressorNet,
    morph_names: Sequence[str],
    *,
    view_mask: torch.Tensor | np.ndarray | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, float] | list[dict[str, float]]:
    """Run inference with `model` and map predictions to clamped `{morph_name: weight}` dicts.

    Accepts:
      - `(D,)` single view or `(V, D)` multi-view for one subject -> returns `dict[str, float]`
      - `(B, V, D)` batch of subjects -> returns `list[dict[str, float]]`
    """
    if len(morph_names) != model.n_morphs:
        raise ValueError(f"len(morph_names) ({len(morph_names)}) != model.n_morphs ({model.n_morphs})")

    model.eval()
    dev = torch.device(device) if device is not None else next(model.parameters()).device

    arr = (
        image_embeddings.detach().to(device=dev, dtype=torch.float32)
        if isinstance(image_embeddings, torch.Tensor)
        else torch.as_tensor(image_embeddings, dtype=torch.float32, device=dev)
    )
    single_subject = arr.ndim in (1, 2)
    if arr.ndim == 1:
        inp = arr.unsqueeze(0).unsqueeze(0)  # (1, 1, D)
    elif arr.ndim == 2:
        inp = arr.unsqueeze(0)  # (1, V, D)
    elif arr.ndim == 3:
        inp = arr  # (B, V, D)
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D image_embeddings, got shape {tuple(arr.shape)}")

    vm_t: torch.Tensor | None = None
    if view_mask is not None:
        vm_t = (
            view_mask.to(device=dev, dtype=torch.bool)
            if isinstance(view_mask, torch.Tensor)
            else torch.as_tensor(view_mask, dtype=torch.bool, device=dev)
        )
        if vm_t.ndim == 1:
            vm_t = vm_t.unsqueeze(0)

    with torch.no_grad():
        preds = model(inp, view_mask=vm_t).cpu().numpy()

    bnds = bounds or {}
    out_list: list[dict[str, float]] = []
    for row in preds:
        d: dict[str, float] = {}
        for name, val in zip(morph_names, row.tolist()):
            lo, hi = bnds.get(name, (-1.0, 1.0))
            d[str(name)] = float(np.clip(val, lo, hi))
        out_list.append(d)

    return out_list[0] if single_subject else out_list


def save_morph_regressor_checkpoint(
    model: MorphRegressorNet,
    morph_names: Sequence[str],
    path: str | Path,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a `MorphRegressorNet` checkpoint (`.pt`) with architecture config and morph names."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "config": model.config_dict(),
        "morph_names": [str(n) for n in morph_names],
        "bounds": {str(k): (float(v[0]), float(v[1])) for k, v in (bounds or {}).items()},
        "metadata": dict(metadata or {}),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, p)
    return p


def load_morph_regressor_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[MorphRegressorNet, list[str], dict[str, Any]]:
    """Load a `MorphRegressorNet` checkpoint written by `save_morph_regressor_checkpoint`."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    cfg = ckpt["config"]
    model = MorphRegressorNet(
        n_morphs=int(cfg["n_morphs"]),
        embed_dim=int(cfg["embed_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        n_res_blocks=int(cfg["n_res_blocks"]),
        dropout=float(cfg.get("dropout", 0.05)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "bounds": ckpt.get("bounds", {}),
        "metadata": ckpt.get("metadata", {}),
        "version": ckpt.get("version", 1),
    }
    return model, [str(n) for n in ckpt["morph_names"]], meta


def _deterministic_image_embedding_fallback(images: Sequence[np.ndarray], embed_dim: int = 1024) -> np.ndarray:
    """Deterministic multi-scale spatial+DCT image descriptor projection `(N, embed_dim)` for offline CPU tests."""
    # Fixed orthogonal-like deterministic projection matrix seeded strictly by embed_dim
    rng = np.random.default_rng(202503 + int(embed_dim))
    feat_dim = 16 * 16 * 3 + 8 * 8  # 768 spatial RGB + 64 luminance DCT = 832
    proj = rng.standard_normal((feat_dim, embed_dim)).astype(np.float32) / np.sqrt(float(feat_dim))

    embs = np.empty((len(images), embed_dim), dtype=np.float32)
    for i, img in enumerate(images):
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        f = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
        small = cv2.resize(f[:, :, :3], (16, 16), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        dct = cv2.dct(gray)[:8, :8]
        feat = np.concatenate([small.ravel(), dct.ravel()], axis=0)
        vec = feat @ proj
        vec /= max(float(np.linalg.norm(vec)), 1e-6)
        embs[i] = vec
    return embs


def extract_dinov2_embeddings(
    images: Sequence[np.ndarray],
    *,
    model_id: str = "facebook/dinov2-large",
    embed_dim: int = 1024,
    local_files_only: bool = True,
    allow_fallback: bool = True,
    device: str = "cpu",
) -> tuple[np.ndarray, str]:
    """Extract `(N, embed_dim)` embeddings using cached Apache-2.0 `facebook/dinov2-large` if present.

    Returns:
        `(embeddings_f32, backend_name)` where `backend_name` is `"dinov2_local"` or
        `"deterministic_dct_fallback"`. Never triggers unexpected network downloads when
        `local_files_only=True`.
    """
    if len(images) == 0:
        return np.zeros((0, embed_dim), dtype=np.float32), "empty"

    try:
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel  # type: ignore

        processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        backbone = AutoModel.from_pretrained(model_id, local_files_only=local_files_only).to(device)
        backbone.eval()

        pil_imgs = []
        for im in images:
            arr = np.asarray(im)
            if arr.dtype != np.uint8:
                arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            pil_imgs.append(Image.fromarray(arr[:, :, :3]))

        inputs = processor(images=pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = backbone(**inputs)
            cls_tok = outputs.last_hidden_state[:, 0, :]
            cls_tok = F.normalize(cls_tok, dim=-1)
            emb = cls_tok.cpu().numpy().astype(np.float32)
        return emb, "dinov2_local"
    except Exception:
        if not allow_fallback:
            raise
        return _deterministic_image_embedding_fallback(images, embed_dim=embed_dim), "deterministic_dct_fallback"
