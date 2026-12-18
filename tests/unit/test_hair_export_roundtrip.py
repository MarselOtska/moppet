"""What each stored form of a groom keeps: the canonical file keeps everything, the compact bundle is lossy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.hair.groom import CanonicalGroom, export_loss_report
from moppet.hair.hybrid_coupling import load_unified_cbhair_v2, save_unified_cbhair_v2


def _groom_at_head_height() -> CanonicalGroom:
    rng = np.random.default_rng(0)
    g, s = 32, 200
    roots = (rng.normal(size=(g, 3)) * 0.06 + np.array([0.0, -0.06, 1.62])).astype(np.float32)   # realistic world heights
    ctrl = (roots[:, None, :] + np.cumsum(rng.normal(size=(g, 8, 3)) * 0.008, axis=1)).astype(np.float32)
    ctrl[:, 0] = roots
    idx = rng.integers(0, g, size=(s, 3)).astype(np.int32)
    w = rng.random((s, 3)).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    return CanonicalGroom(
        guide_ctrl=ctrl, guide_roots=roots, guide_normals=rng.normal(size=(g, 3)).astype(np.float32), guide_uv=rng.random((g, 2)).astype(np.float32),
        strands=(roots[idx[:, 0]][:, None, :] + np.cumsum(rng.normal(size=(s, 16, 3)) * 0.004, axis=1)).astype(np.float32),
        child_guide_idx=idx, child_guide_w=w, strand_layer=rng.integers(0, 4, size=s).astype(np.uint8), meta={"case": "demo"},
    )


def test_the_canonical_file_loses_nothing_and_the_compact_bundle_reports_what_it_loses(tmp_path: Path) -> None:
    groom = _groom_at_head_height()
    rep = export_loss_report(groom, tmp_path)

    assert rep["groom_npz"]["max_abs_error_mm"] == 0.0 and rep["groom_npz"]["attributes_lost"] == []
    cb = rep["cbhair_v2"]
    # Unified cbhair v2 defaults to lossless float32 coordinates (0.0 mm drift at head height),
    # while still dropping per-strand child arrays.
    assert cb["guide_ctrl_max_abs_error_mm"] == 0.0
    assert cb["root_max_abs_error_mm"] == 0.0
    assert set(cb["attributes_lost"]) == {"strands", "child_guide_idx", "child_guide_w", "strand_layer"}

    # Legacy float16 mode remains supported and exhibits ~0.1-1.0 mm quantization error at Z ~ 1.62 m.
    n_g = len(groom.guide_ctrl)
    fp16_path = tmp_path / "roundtrip_fp16.cbhair"
    save_unified_cbhair_v2(
        fp16_path,
        guide_ctrl=groom.guide_ctrl,
        guide_roots=groom.guide_roots,
        guide_normals=groom.guide_normals,
        guide_uv=groom.guide_uv,
        guide_albedo_lin=np.full((n_g, 3), 0.5, np.float32),
        guide_roughness=np.full((n_g,), 0.3, np.float32),
        head_center=groom.guide_roots.mean(axis=0),
        part_x_m=0.0,
        metadata={},
        coord_dtype="float16",
    )
    cb16 = load_unified_cbhair_v2(fp16_path)
    ctrl_err_mm = float(np.abs(cb16["guide_ctrl"].astype(np.float64) - groom.guide_ctrl.astype(np.float64)).max() * 1000.0)
    root_err_mm = float(np.abs(cb16["guide_roots"].astype(np.float64) - groom.guide_roots.astype(np.float64)).max() * 1000.0)
    assert 0.1 < ctrl_err_mm < 1.0
    assert root_err_mm > 0.1
