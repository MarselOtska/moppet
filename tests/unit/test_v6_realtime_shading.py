"""Unit tests for Goal 52 calibrated 8-light real-time physical hair shading (`v6_realtime_shading.py`)."""
from __future__ import annotations

import torch

from moppet.hair.v6_realtime_shading import (
    EIGHT_LIGHT_ENVS_V6,
    build_calibrated_8light_rig_v6,
    compute_physical_hair_scattering_v6,
)


def test_v6_8light_calibrated_shading_energy_and_parity() -> None:
    """Verify all 8 lighting environments share identical BRDF weights and preserve physical dark/blonde backlight bounds."""
    assert len(EIGHT_LIGHT_ENVS_V6) == 8
    ref_rig = build_calibrated_8light_rig_v6("studio_matched")
    for env in EIGHT_LIGHT_ENVS_V6:
        rig = build_calibrated_8light_rig_v6(env)
        assert rig.spec_r_weight == ref_rig.spec_r_weight == 1.0
        assert rig.spec_trt_weight == ref_rig.spec_trt_weight == 1.0
        assert rig.tt_weight == ref_rig.tt_weight == 1.0
        assert rig.exposure == ref_rig.exposure == 1.0
        assert len(rig.lights) >= 2

    M = 256
    means = torch.zeros((M, 3), dtype=torch.float32)
    means[:, 0] = torch.linspace(-0.08, 0.08, M)
    tang = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32).expand(M, 3).contiguous()
    rough = torch.full((M,), 0.25, dtype=torch.float32)
    cam = torch.tensor([0.0, -0.75, 0.0], dtype=torch.float32)
    macro_n = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32).expand(M, 3).contiguous()

    # Check BOTH platinum blonde AND dark espresso across all 8 lights (no NaNs, bounded backlight!)
    for name, alb_rgb in [("platinum", [0.78, 0.75, 0.68]), ("espresso", [0.055, 0.042, 0.032])]:
        alb = torch.tensor(alb_rgb, dtype=torch.float32).view(1, 3).expand(M, 3).contiguous()
        lums = {}
        for env in EIGHT_LIGHT_ENVS_V6:
            rig = build_calibrated_8light_rig_v6(env)
            rad = compute_physical_hair_scattering_v6(means, tang, alb, rough, cam, rig, macro_normals=macro_n)
            assert torch.isfinite(rad).all()
            assert float(rad.min().item()) >= 0.0
            lums[env] = float(rad.mean().item())
        # Backlight must never explode (>2.2x studio) on blonde nor collapse (<0.25x studio) on dark hair!
        ratio_bl = lums["backlight"] / max(lums["studio_matched"], 1e-6)
        assert 0.25 <= ratio_bl <= 2.20, f"{name} backlight/studio ratio out of bounds: {ratio_bl:.3f}"
        # Grazing rim must remain physically responsive (>0.35x studio)
        ratio_gr = lums["grazing_rim"] / max(lums["studio_matched"], 1e-6)
        assert 0.35 <= ratio_gr <= 2.20, f"{name} grazing/studio ratio out of bounds: {ratio_gr:.3f}"
