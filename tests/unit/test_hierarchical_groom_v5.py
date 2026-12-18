"""Goal 22 unit tests: Hierarchical lock authoring, zero cross-part child bindings & calibrated physical diameters."""
from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import HairOnlyAcceptanceVolume, build_canonical_scalp_map
from moppet.hair.hairstyle_semantics import HairstyleDefinition
from moppet.hair.hierarchical_groom import HierarchicalGroomConfig, expand_hierarchical_groom_v5


def test_hierarchical_groom_part_isolation_diameters_and_root_pinning() -> None:
    """Goal 22: Zero cross-part bindings, 0.000mm root drift, calibrated physical diameters & true lock hierarchy."""
    nu, nv = 24, 18
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    v = np.linspace(0.10, np.pi - 0.10, nv)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    verts = np.stack([
        hc[0] + 0.082 * np.sin(vv) * np.cos(uu),
        hc[1] + 0.098 * np.sin(vv) * np.sin(uu),
        hc[2] + 0.108 * np.cos(vv),
    ], axis=-1).reshape(-1, 3).astype(np.float32)
    faces = []
    for i in range(nu):
        inext = (i + 1) % nu
        for j in range(nv - 1):
            a, b, c, d = i * nv + j, inext * nv + j, inext * nv + j + 1, i * nv + j + 1
            faces.extend([[a, b, c], [a, c, d]])
    faces_a = np.asarray(faces, dtype=np.int32)
    hw = np.ones((len(verts),), dtype=np.float32)
    scalp = build_canonical_scalp_map(verts, faces_a, hw, head_center=hc, uv_resolution=64, symmetry=True)

    G = 24
    bmin, bmax = hc - 0.18, hc + 0.18
    xs = np.linspace(bmin[0], bmax[0], G)
    ys = np.linspace(bmin[1], bmax[1], G)
    zs = np.linspace(bmin[2], bmax[2], G)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    body_sdf = (np.sqrt((gx - hc[0]) ** 2 + (gy - hc[1]) ** 2 + (gz - hc[2]) ** 2) - 0.092).astype(np.float32)
    vol = HairOnlyAcceptanceVolume(
        bbox_min=bmin.astype(np.float32), bbox_max=bmax.astype(np.float32),
        grid_res=G, voxel_size_m=float((bmax[0] - bmin[0]) / (G - 1)),
        occ_hair_only=body_sdf > 0.0, occ_nonhair_body=body_sdf <= 0.0, sdf_m=body_sdf,
    )

    # 128 guides draping smoothly down
    sv = scalp.scalp_verts_world
    sn = scalp.scalp_normals_world
    suv = scalp.scalp_uv
    g_sel = np.linspace(0, len(sv) - 1, 128, dtype=np.int64)
    g_r, g_n, g_u = sv[g_sel], sn[g_sel], suv[g_sel]
    t = np.linspace(0.0, 1.0, 8, dtype=np.float32)[None, :, None]
    g_ctrl = g_r[:, None, :] + g_n[:, None, :] * (0.025 * np.sin(np.pi * t)) - np.array([0.0, 0.0, 0.14], np.float32) * t
    g_ctrl[:, 0, :] = g_r

    hdef = HairstyleDefinition(
        archetype="draped", has_part=True, part_type="left_side", part_x_norm=0.22,
        part_curve_world=np.stack([np.full(10, hc[0] + 0.018), np.linspace(hc[1] - 0.08, hc[1] + 0.06, 10), np.full(10, hc[2] + 0.09)], axis=-1).astype(np.float32),
        regional_density_uv=np.ones((64, 64), dtype=np.float32),
    )

    out = expand_hierarchical_groom_v5(
        g_ctrl, g_r, g_n, g_u, scalp, vol, body_sdf, hdef,
        cfg=HierarchicalGroomConfig(n_strands=4096, n_eval=16, n_primary_locks=28, seed=2026),
    )
    assert out["strands"].shape == (4096, 16, 3)
    assert np.isfinite(out["strands"]).all()
    assert out["meta"]["max_root_drift_mm"] < 1e-4
    assert out["meta"]["cross_part_child_bindings"] == 0
    assert 50.0 <= out["meta"]["mean_diameter_um"] <= 78.0
    assert out["meta"]["n_primary_locks"] >= 20
    assert out["meta"]["n_secondary_sublocks"] == out["meta"]["n_primary_locks"] * 4
    assert np.allclose(out["child_guide_w"].sum(axis=-1), 1.0, atol=1e-4)
