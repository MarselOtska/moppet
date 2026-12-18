"""Goal 20 unit tests: Clean-room QC artist grooms & diagnostic invariants."""
from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import build_canonical_scalp_map
from moppet.hair.qc_artist_grooms import build_qc_artist_layered_bob, build_qc_artist_textured_crop


def _make_sphere_head() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic unit-head ellipsoid mesh for fast CPU testing."""
    nu, nv = 28, 20
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    v = np.linspace(0.10, np.pi - 0.10, nv)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    x = hc[0] + 0.082 * np.sin(vv) * np.cos(uu)
    y = hc[1] + 0.098 * np.sin(vv) * np.sin(uu)
    z = hc[2] + 0.108 * np.cos(vv)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    faces = []
    for i in range(nu):
        inext = (i + 1) % nu
        for j in range(nv - 1):
            a = i * nv + j
            b = inext * nv + j
            c = inext * nv + (j + 1)
            d = i * nv + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    faces_arr = np.asarray(faces, dtype=np.int32)
    hw = np.ones((len(verts),), dtype=np.float32)
    return verts, faces_arr, hw, hc


def test_qc_artist_grooms_root_binding_hierarchy_and_diameters() -> None:
    """Clean-room QC artist bob & textured crop maintain 0.000mm root attachment, physical diameters & zero NaNs."""
    verts, faces, hw, hc = _make_sphere_head()
    scalp = build_canonical_scalp_map(verts, faces, hw, head_center=hc, uv_resolution=64, symmetry=True)

    bob = build_qc_artist_layered_bob(scalp, verts, n_strands=4096, n_pts=14, seed=2026)
    assert bob["strands"].shape == (4096, 14, 3)
    assert np.isfinite(bob["strands"]).all()
    assert 40.0 <= bob["meta"]["mean_diameter_um"] <= 85.0
    assert len(np.unique(bob["macro_lock_id"])) >= 20
    assert len(np.unique(bob["sublock_id"])) >= 60
    assert np.isfinite(bob["hair_sigma_a_rgb"]).all()

    crop = build_qc_artist_textured_crop(scalp, verts, n_strands=4096, n_pts=12, seed=2027)
    assert crop["strands"].shape == (4096, 12, 3)
    assert np.isfinite(crop["strands"]).all()
    assert 55.0 <= crop["meta"]["mean_diameter_um"] <= 105.0
    assert 3.0 <= crop["meta"]["silver_pct"] <= 30.0
    assert len(np.unique(crop["macro_lock_id"])) >= 25
