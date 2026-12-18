"""Goal 21 unit tests: Semantic HairstyleDefinition, part-separated signed flow & multi-view contradiction detection."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from moppet.hair.canonical_scalp import CalibratedViewMask, HairOnlyAcceptanceVolume, build_canonical_scalp_map
from moppet.hair.hairstyle_semantics import (
    HairstyleDefinition,
    compute_crown_arch_penalty_torch,
    enforce_part_separated_signed_flow_v5,
    infer_hairstyle_definition_v5,
)


def _dummy_head_and_vol() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, HairOnlyAcceptanceVolume]:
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

    # Create a 32^3 volume around head with an artificial upper-left hull corner peak to test crown arch smoothing!
    G = 32
    bmin = hc - 0.18
    bmax = hc + 0.18
    vox = float((bmax[0] - bmin[0]) / (G - 1))
    xs = np.linspace(bmin[0], bmax[0], G)
    ys = np.linspace(bmin[1], bmax[1], G)
    zs = np.linspace(bmin[2], bmax[2], G)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    r = np.sqrt((gx - hc[0]) ** 2 + (gy - hc[1]) ** 2 + (gz - hc[2]) ** 2)
    occ = (r >= 0.095) & (r <= 0.132) & (gz >= hc[2] - 0.10)
    # Add isolated polygonal horn at +X/+Z
    horn = ((gx - (hc[0] + 0.095)) ** 2 + (gy - hc[1]) ** 2 + (gz - (hc[2] + 0.125)) ** 2) < 0.025 ** 2
    occ = occ | horn
    vol = HairOnlyAcceptanceVolume(
        bbox_min=bmin.astype(np.float32),
        bbox_max=bmax.astype(np.float32),
        grid_res=G,
        voxel_size_m=vox,
        occ_hair_only=occ,
        occ_nonhair_body=np.zeros_like(occ),
        sdf_m=np.where(occ, -0.01, 0.02).astype(np.float32),
    )
    return verts, faces_a, hw, hc, vol


def test_part_separated_signed_flow_and_contradiction_roundtrip(tmp_path: Path) -> None:
    """Goal 21: Signed flow diverges across part line without smoothing bleed, contradictions detected, lossless roundtrip."""
    verts, faces, hw, hc, vol = _dummy_head_and_vol()
    scalp = build_canonical_scalp_map(verts, faces, hw, head_center=hc, uv_resolution=64, symmetry=True)

    # Create 2 synthetic views with deliberate front-vs-back width contradiction (1.35x front vs 0.90x back!)
    H = W = 128
    K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    views, rgbs = [], []
    for name, yaw_deg, w_px in [("front", 0.0, 48), ("back", 180.0, 28)]:
        az = np.radians(yaw_deg)
        cpos = hc.astype(np.float64) + 0.85 * np.array([-np.sin(az), -np.cos(az), 0.02])
        fwd = hc.astype(np.float64) - cpos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ cpos
        hm = np.zeros((H, W), dtype=np.float32)
        hm[24:100, 64 - w_px // 2 : 64 + w_px // 2] = 1.0
        sm = np.zeros((H, W), dtype=np.float32)
        views.append(CalibratedViewMask(name, K, R, t, W, H, hm, sm))
        rgbs.append(np.full((H, W, 3), 180, dtype=np.uint8))

    class _Style:
        archetype = "draped"
        has_part = True
        part_x_m = float(hc[0] + 0.018)
        part_confidence = 0.82
        part_curve_uv = None
        part_curve_world = None
        part_hypotheses = [{"part_x_m": float(hc[0] + 0.018), "conf": 0.82}]
        whorl_uv = np.array([0.52, 0.62], dtype=np.float32)
        whorl_world = hc + np.array([0.008, 0.05, 0.088], dtype=np.float32)
        whorl_spin = 1.0
        ear_draped_left = 0.85
        ear_draped_right = 0.80
        z_hair_min = float(hc[2] - 0.11)
        crown_loft_m = 0.032

    hdef = infer_hairstyle_definition_v5(vol, scalp, _Style(), views, rgbs, verts, uv_res=64)
    assert hdef.has_part and hdef.part_type == "left_side"
    assert hdef.multiview_consistency["contradiction_detected"] is True
    assert hdef.multiview_consistency["front_vs_back_width_ratio"] > 1.35
    assert float(np.median(hdef.regional_density_uv[hdef.anatomical_zone_uv == 5])) >= 0.70  # rear occiput density floor

    # Test part-separated signed flow: opposite sides across part MUST diverge (negative or low X-dot!)
    ori_in = np.zeros((24, 24, 24, 3), dtype=np.float32)
    ori_in[..., 2] = -1.0  # naive vertical down field before part separation
    conf_in = np.full((24, 24, 24), 0.6, dtype=np.float32)
    ori_out, _, stats = enforce_part_separated_signed_flow_v5(ori_in, conf_in, vol, scalp, hdef)
    assert np.isfinite(ori_out).all()
    assert stats["part_sides_diverge"] is True, f"Expected diverging part sides, got {stats}"

    # Crown arch penalty must fire strongly on the artificial horn and vanish on smooth crown strands
    st_horn = torch.tensor([[[hc[0], hc[1], hc[2] + 0.10], [hc[0] + 0.10, hc[1], hc[2] + 0.13]]], dtype=torch.float32)
    st_smooth = torch.tensor([[[hc[0], hc[1], hc[2] + 0.10], [hc[0] + 0.05, hc[1], hc[2] + 0.105]]], dtype=torch.float32)
    p_horn = float(compute_crown_arch_penalty_torch(st_horn, torch.as_tensor(hc), torch.as_tensor(hdef.crown_arch_max_rad_m), hdef.crown_arch_z_band_m).item())
    p_smooth = float(compute_crown_arch_penalty_torch(st_smooth, torch.as_tensor(hc), torch.as_tensor(hdef.crown_arch_max_rad_m), hdef.crown_arch_z_band_m).item())
    assert p_horn > p_smooth + 1e-4

    # Deterministic save/load roundtrip
    out_p = tmp_path / "hdef.npz"
    hdef.save(out_p)
    hdef2 = HairstyleDefinition.load(out_p)
    assert hdef2.part_type == hdef.part_type
    assert np.allclose(hdef2.part_side_sign_uv, hdef.part_side_sign_uv)
    assert np.allclose(hdef2.regional_density_uv, hdef.regional_density_uv)
