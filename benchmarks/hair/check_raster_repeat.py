# SPDX-License-Identifier: MIT
"""Measure repeated outputs and derivatives for identical finite CUDA inputs."""

import argparse
from pathlib import Path

import torch
from replay_baseline import write_json

from moppet.hair.gaussian_hair import (
    get_gaussian_hair_cuda_dll,
    rasterize_cylindrical_hair,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if get_gaussian_hair_cuda_dll() is None:
        raise RuntimeError("CUDA hair rasterizer unavailable")
    torch.manual_seed(42)
    n, size = 256, 96
    xy = torch.rand(n, 2, device="cuda") * 64 + 16
    depth = torch.linspace(0.88, 1.04, n, device="cuda")
    conic = torch.tensor([0.035, 0.001, 0.03], device="cuda").expand(n, 3).contiguous()
    rgb = torch.rand(n, 3, device="cuda")
    opacity = torch.rand(n, device="cuda") * 0.45 + 0.20
    radius = torch.full((n,), 17, device="cuda", dtype=torch.int32)
    bg = torch.rand(size, size, 3, device="cuda")
    head = torch.ones(size, size, device="cuda")
    weight = torch.randn_like(bg)
    variables = [t.requires_grad_() for t in (xy, depth, conic, rgb, opacity)]
    names = ["rgb", "alpha", "d_xy", "d_depth", "d_conic", "d_rgb", "d_opacity"]
    first = None
    deltas = []
    for _ in range(8):
        image, alpha = rasterize_cylindrical_hair(
            *variables, radius, bg, head, head_margin=0.002, depth_tau=0.012
        )
        gradients = torch.autograd.grad((image * weight).sum() + alpha.sum(), variables)
        result = [t.detach() for t in (image, alpha, *gradients)]
        if not all(bool(t.isfinite().all()) for t in result):
            raise ValueError("Nonfinite repeated result")
        if first is None:
            first = result
        else:
            deltas.append(
                {
                    name: float((a - b).abs().max())
                    for name, a, b in zip(names, result, first)
                }
            )
    write_json(
        args.output,
        {
            "seed": 42,
            "executions": 8,
            "segments": n,
            "image_size": size,
            "max_absolute_difference_against_first": deltas,
        },
    )


if __name__ == "__main__":
    main()
