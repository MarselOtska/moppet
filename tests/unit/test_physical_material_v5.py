"""Goal 23 unit tests: Shared HairMaterialV5 schema, neighborhood dual-scattering & crevice contrast."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.gaussian_hair import build_matched_light_rig
from moppet.hair.physical_material import (
    HairMaterialV5,
    compute_gaussian_hair_scattering_v5,
    compute_hair_crevice_optics_v5,
    compute_sublock_macro_normals_torch,
)


def test_v5_neighborhood_dual_scattering_and_crevice_contrast() -> None:
    """Goal 23: Isolated silver fiber in dark hair avoids multi-scatter blowout; blonde crevices have real contrast."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hc = torch.tensor([0.0, -0.06, 1.58], device=dev)
    rig = build_matched_light_rig("directional_key")
    cam = torch.tensor([0.0, -0.85, 1.60], device=dev)

    # Build a synthetic lock bundle of 512 strands around a curved cranial patch
    rng = np.random.default_rng(2026)
    N, P = 512, 12
    az = rng.uniform(-0.8, 0.8, size=N).astype(np.float32)
    r_off = rng.uniform(0.085, 0.115, size=N).astype(np.float32)
    t = np.linspace(0.0, 1.0, P, dtype=np.float32)[None, :]
    x = r_off[:, None] * np.sin(az[:, None]) * (1.0 + 0.08 * t)
    y = np.broadcast_to(-0.06 - r_off[:, None] * np.cos(az[:, None]), (N, P)).copy()
    z = np.broadcast_to(1.66 - 0.14 * t, (N, P)).copy()
    strands = torch.as_tensor(np.stack([x, y, z], axis=-1), device=dev, dtype=torch.float32)
    sub_id = torch.as_tensor(np.arange(N) // 16, device=dev, dtype=torch.long)

    mids = 0.5 * (strands[:, :-1] + strands[:, 1:]).reshape(-1, 3)
    tang = torch.nn.functional.normalize((strands[:, 1:] - strands[:, :-1]).reshape(-1, 3), dim=-1)
    rough = torch.full((mids.shape[0],), 0.26, device=dev)
    mnrm = compute_sublock_macro_normals_torch(strands, hc, sub_id)

    # Case 1: Full platinum blonde bundle -> must have real dynamic range (not flat white!) & no NaNs
    alb_blonde = torch.full((mids.shape[0], 3), 0.58, device=dev)
    opt_b = compute_hair_crevice_optics_v5(strands, alb_blonde, hc, rig, grid_res=48)
    rad_b = compute_gaussian_hair_scattering_v5(mids, tang, alb_blonde, rough, cam, rig, optics=opt_b, macro_normals=mnrm)
    assert torch.isfinite(rad_b).all()
    lum_b = 0.2126 * rad_b[:, 0] + 0.7152 * rad_b[:, 1] + 0.0722 * rad_b[:, 2]
    # Real contrast between lit crest (P90) and shadowed crevice (P10)
    assert float((torch.quantile(lum_b, 0.90) / torch.quantile(lum_b, 0.10).clamp(min=1e-4)).item()) > 1.8

    # Case 2: Isolated silver fiber inside 95% dark espresso hair vs identical silver fiber inside 100% blonde!
    alb_mix = torch.full((mids.shape[0], 3), 0.025, device=dev)
    alb_mix[:11] = 0.65  # strand 0 is an isolated silver fiber!
    alb_all_silver = torch.full((mids.shape[0], 3), 0.65, device=dev)
    opt_mix = compute_hair_crevice_optics_v5(strands, alb_mix, hc, rig, grid_res=48)
    opt_all = compute_hair_crevice_optics_v5(strands, alb_all_silver, hc, rig, grid_res=48)
    rad_mix = compute_gaussian_hair_scattering_v5(mids, tang, alb_mix, rough, cam, rig, optics=opt_mix, macro_normals=mnrm)
    rad_all = compute_gaussian_hair_scattering_v5(mids, tang, alb_all_silver, rough, cam, rig, optics=opt_all, macro_normals=mnrm)
    # Isolated silver fiber in dark hair MUST be dimmer than same silver fiber surrounded by white multi-scattering!
    assert float(rad_mix[:11].mean().item()) < float(rad_all[:11].mean().item()) * 0.85

    # Schema serialization & Cycles config bridge
    mat = HairMaterialV5(bsdf_model="CHIANG", melanin=0.07, mean_diameter_um=64.0)
    ccfg = mat.to_cycles_material_cfg()
    assert ccfg["parametrization"] == "ABSORPTION" and ccfg["cap_in_hair_mask"] is False
    assert mat.to_dict()["mean_diameter_um"] == 64.0
