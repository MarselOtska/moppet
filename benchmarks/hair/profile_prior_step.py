# SPDX-License-Identifier: MIT
"""Measure small synthetic training steps on the existing priors. Saves no weights."""

import argparse
import statistics
import time
from pathlib import Path

import torch
from replay_baseline import write_json

from moppet.hair.scalp_rectified_flow import (
    ScalpRectifiedFlowUNet,
    rectified_flow_velocity_loss,
)
from moppet.hair.spectral_pca_prior import CoarseFineHairPriorNet


def benchmark(model, objective):
    model = model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = objective(model)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite synthetic loss")
        times.append(1000 * (time.perf_counter() - start))
    return {
        "warmup_ms": times[0],
        "step_ms": times[1:],
        "median_ms": statistics.median(times[1:]),
        "peak_pytorch_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(42)
    rgb = torch.rand(1, 3, 128, 128, device="cuda")
    coeffs = torch.randn(1, 64, 16, 16, device="cuda")
    spectral = CoarseFineHairPriorNet(
        embed_dim=64, num_heads=4, num_blocks=1, uv_size=16, decoder_ch=48
    )
    pca = benchmark(spectral, lambda net: (net(rgb).pca_full - coeffs).square().mean())
    del spectral
    torch.cuda.empty_cache()
    z0, z1 = torch.randn(2, 1, 16, 16, 16, device="cuda")
    cond = torch.randn(1, 16, 16, 16, device="cuda")
    cls = torch.randn(1, 32, device="cuda")
    tokens = torch.randn(1, 4, 32, device="cuda")
    cam = torch.randn(1, 16, device="cuda")
    mask = torch.ones(1, 1, 16, 16, device="cuda")
    t = torch.tensor([0.5], device="cuda")
    flow = ScalpRectifiedFlowUNet(
        latent_ch=16, cond_in_ch=16, cls_dim=32, ctx_dim=32, cam_dim=16, base_ch=32
    )

    def objective(net):
        velocity = net((z0 + z1) / 2, t, cond=cond, cls_tok=cls, tokens=tokens, cam=cam)
        return rectified_flow_velocity_loss(velocity, z0, z1, mask)

    write_json(
        args.output,
        {
            "seed": 42,
            "batch_size": 1,
            "uv_size": 16,
            "workload": "random synthetic tensors",
            "spectral": pca,
            "rectified_flow": benchmark(flow, objective),
        },
    )


if __name__ == "__main__":
    main()
