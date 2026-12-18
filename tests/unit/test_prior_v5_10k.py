"""Goal 24 unit tests: Clean-room 10K corpus seed isolation, GPU conditioning renderer & V5LocalPatchPriorNet."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from moppet.hair.prior_v5_10k import (
    GlobalSpectralBaselineNet,
    V5_TRAIN_FAMILIES,
    V5_VAL_OOD_FAMILIES,
    V5LocalPatchPriorNet,
    compute_v5_prior_loss,
    generate_cleanroom_groom_batch_v5,
    render_4view_conditioning_gpu,
)


def test_v5_corpus_isolation_and_local_patch_prior_forward_backward() -> None:
    """Verify sealed seed band rejection, zero-penetration procedural batch, and V5LocalPatchPriorNet gradients."""
    # Sealed band 1_100_000..1_199_999 MUST raise ValueError!
    with pytest.raises(ValueError):
        generate_cleanroom_groom_batch_v5(4, seed_start=1_100_005, families=V5_TRAIN_FAMILIES)

    batch = generate_cleanroom_groom_batch_v5(8, seed_start=100_000, families=V5_TRAIN_FAMILIES)
    assert batch["rel_curves"].shape == (8, 256, 8, 3)
    assert float(np.abs(batch["rel_curves"][:, :, 0, :]).max()) == 0.0
    assert np.isfinite(batch["curves_world"]).all()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cw = torch.as_tensor(batch["curves_world"], device=dev)
    roots = torch.as_tensor(batch["roots"], device=dev)
    rel = torch.as_tensor(batch["rel_curves"], device=dev)
    occ = torch.as_tensor(batch["occ"], device=dev)
    hr = torch.as_tensor(batch["head_radii"], device=dev)

    cond = render_4view_conditioning_gpu(cw, occ, hr, img_res=32)
    assert cond.shape == (8, 4, 4, 32, 32)
    vmask = torch.ones((8, 4), device=dev)
    vmask[:, 3] = 0.0  # test 3-view dropout masking

    for net in (GlobalSpectralBaselineNet(4).to(dev), V5LocalPatchPriorNet(4, d_model=96).to(dev)):
        p_rel, p_occ, p_lv = net(cond, vmask, hr)
        assert p_rel.shape == (8, 256, 8, 3)
        assert float(p_rel[:, :, 0, :].abs().max().item()) == 0.0
        loss, stats = compute_v5_prior_loss(p_rel, p_occ, p_lv, rel, occ, roots, hr)
        assert torch.isfinite(loss) and stats["pos_mm"] >= 0.0
        loss.backward()
    assert len(set(V5_TRAIN_FAMILIES) & set(V5_VAL_OOD_FAMILIES)) == 0
