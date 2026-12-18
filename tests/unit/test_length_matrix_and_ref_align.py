"""Unit tests for pluggable reference alignment (Delta-Lab masks, 3D envelope) and Scalp-Band Hair-Length Matrix combing."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from moppet.hair.length_matrix_comb import (
    N_BANDS,
    N_SECTORS,
    compute_scalp_banding,
    estimate_hair_length_matrix,
    generate_length_locked_combed_guides,
)
from moppet.priors.ref_align import (
    estimate_3d_hair_envelope,
    extract_palette_invariant_hair_mask,
    list_ref_edit_models,
    project_3d_envelope_bbox,
    score_aligned_hair_candidate,
    validate_ref_edit_backend,
)


def _make_scalp_and_head():
    """Synthetic skull + scalp hemisphere + ear pinna points for clean-room unit tests."""
    head = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(head.vertices, dtype=np.float64)
    V[:, 0] *= 0.082
    V[:, 1] *= 0.098
    V[:, 2] *= 0.115
    hc = np.array([0.0, -0.02, 1.60], dtype=np.float64)
    V += hc[None, :]
    F = np.asarray(head.faces, dtype=np.int64)
    N = np.asarray(head.vertex_normals, dtype=np.float64)

    # Ear pinna mask at +-X lateral sides
    ear_mask = (np.abs(V[:, 0] - hc[0]) > 0.072) & (np.abs(V[:, 2] - (hc[2] - 0.01)) < 0.028) & (np.abs(V[:, 1] - hc[1]) < 0.025)
    # Scalp hemisphere above brow/nape excluding ears & anterior face
    is_scalp = ((V[:, 2] > hc[2] + 0.025) | (V[:, 1] > hc[1] + 0.020)) & (~ear_mask)
    s_idx = np.nonzero(is_scalp)[0]
    g2l = np.full(len(V), -1, dtype=np.int64)
    g2l[s_idx] = np.arange(len(s_idx))
    f_ok = is_scalp[F[:, 0]] & is_scalp[F[:, 1]] & is_scalp[F[:, 2]]
    sf = g2l[F[f_ok]]
    sv = V[s_idx]
    sn = N[s_idx]
    w_tri = np.ones(len(sf), dtype=np.float64) / max(len(sf), 1)

    # Synthetic chin-length bob shell wrapping the head down to z = 1.46
    bob_pts = []
    for ang in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        if abs(ang) < 0.55:  # open front face
            continue
        for z in np.linspace(1.46, 1.73, 18):
            r = 0.118 + 0.015 * np.sin((z - 1.46) / 0.27 * np.pi)
            bob_pts.append([hc[0] + r * np.sin(ang), hc[1] - r * np.cos(ang), z])
    return V, N, F, sv, sn, sf, w_tri, hc, ear_mask, np.asarray(bob_pts, dtype=np.float64)


def test_ref_edit_backend_registry_blocks_qwen_and_allows_approved_models():
    models = {m["id"] for m in list_ref_edit_models()}
    assert {"nano_banana", "moss", "gpt_image_2_6", "custom_comfy"} <= models
    assert validate_ref_edit_backend("nano_banana") == "nano_banana"
    assert validate_ref_edit_backend("MOSS") == "moss"
    assert validate_ref_edit_backend("gpt-image-2.6") == "gpt_image_2_6"
    with pytest.raises(ValueError, match="non-commercial"):
        validate_ref_edit_backend("qwen21")


def test_palette_invariant_delta_lab_hair_mask_works_for_human_and_alien_palettes():
    H, W = 256, 256
    yy, xx = np.mgrid[0:H, 0:W]
    head_sil = ((xx - 128) / 50.0) ** 2 + ((yy - 128) / 64.0) ** 2 <= 1.0
    bare_depth = np.where(head_sil, 0.85, 100.0).astype(np.float32)
    ear_mask = (((xx - 78) / 8.0) ** 2 + ((yy - 128) / 14.0) ** 2 <= 1.0) | (
        ((xx - 178) / 8.0) ** 2 + ((yy - 128) / 14.0) ** 2 <= 1.0
    )
    hair_gt = (((xx - 128) / 68.0) ** 2 + ((yy - 102) / 56.0) ** 2 <= 1.0) & (yy < 165) & (
        (~head_sil) | (yy < 92)
    ) & (~ear_mask)

    for skin_rgb, hair_rgb in (
        ([188, 138, 112], [58, 42, 34]),    # Warm mature human skin + dark brown hair (Rex-like)
        ([155, 162, 198], [228, 214, 194]), # Lavender-blue skin + platinum blonde hair (Vela-like)
    ):
        bare = np.full((H, W, 3), 118, dtype=np.uint8)
        bare[head_sil] = skin_rgb
        aligned = bare.copy()
        aligned[hair_gt] = hair_rgb
        hm, sm, fg, stats = extract_palette_invariant_hair_mask(
            aligned, bare, bare_depth, ear_mask_2d=ear_mask.astype(np.float32)
        )
        iou = float(((hm > 0.5) & hair_gt).sum() / max(((hm > 0.5) | hair_gt).sum(), 1))
        assert iou > 0.85, f"Low Delta-Lab hair IoU={iou:.3f} for skin={skin_rgb}"
        assert stats["ear_overlap_px"] == 0
        assert stats["exposed_skin_med_dE"] < 2.0


def test_3d_hair_envelope_projection_and_candidate_scoring():
    W, H = 512, 512
    f = 1024.0
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    hc = np.array([0.0, -0.02, 1.60], dtype=np.float64)
    # Front camera looking toward +Y
    R_f = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t_f = -R_f @ (hc + np.array([0.0, -0.85, 0.0]))
    cam_f = {"K": K.tolist(), "R": R_f.tolist(), "t": t_f.tolist(), "width": W, "height": H}
    # Back camera looking toward -Y
    R_b = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    t_b = -R_b @ (hc + np.array([0.0, 0.85, 0.0]))
    cam_b = {"K": K.tolist(), "R": R_b.tolist(), "t": t_b.tolist(), "width": W, "height": H}

    hm_f = np.zeros((H, W), dtype=np.float32)
    hm_f[100:390, 130:382] = 1.0
    env = estimate_3d_hair_envelope(cam_f, hm_f, hc)
    assert env.z_crown_m > hc[2] + 0.08
    assert env.z_hem_m < hc[2] - 0.08
    u0, v0, u1, v1 = project_3d_envelope_bbox(env, cam_b)
    assert (u1 - u0) > 200.0 and (v1 - v0) > 240.0

    # Candidate matching full width beats shrunk back candidate
    bare_b = np.full((H, W, 3), 120, dtype=np.uint8)
    bare_b[140:420, 190:322] = [160, 165, 200]
    dep_b = np.where((bare_b[..., 2] > 150), 0.85, 100.0).astype(np.float32)
    cand_full = bare_b.copy()
    cand_full[int(v0) : int(v1), int(u0) : int(u1)] = [225, 212, 192]
    cand_small = bare_b.copy()
    cand_small[int(v0 + 35) : int(v1 - 45), int(u0 + 45) : int(u1 - 45)] = [225, 212, 192]
    s_full = score_aligned_hair_candidate(cand_full, bare_b, dep_b, cam_b, env)
    s_small = score_aligned_hair_candidate(cand_small, bare_b, dep_b, cam_b, env)
    assert s_full["total_cost"] < s_small["total_cost"]


def test_scalp_banding_hair_length_matrix_and_inextensible_combed_guides():
    V, N, F, sv, sn, sf, w_tri, hc, ear_mask, bob_pts = _make_scalp_and_head()
    banding = compute_scalp_banding(sv, hc, part_x_local=0.036)
    assert banding.band_idx.min() >= 0 and banding.band_idx.max() < N_BANDS
    assert banding.sector_idx.min() >= 0 and banding.sector_idx.max() < N_SECTORS
    assert set(np.unique(banding.part_side).tolist()) == {-1, 1}

    lmat = estimate_hair_length_matrix(sv, hc, banding, hair_shell_verts=bob_pts, ear_tuck_sides=(True, True))
    assert lmat.length_matrix_m.shape == (N_BANDS, N_SECTORS)
    # Key physical invariant for a chin-length combed bob:
    # Front hairline & crown strands MUST be long (>= 20 cm), LONGER than lower nape strands!
    assert lmat.front_mean_len_cm >= 20.0, f"Front hair got chopped too short: {lmat.front_mean_len_cm} cm"
    assert lmat.crown_mean_len_cm > lmat.nape_mean_len_cm + 5.0

    out = generate_length_locked_combed_guides(
        sv, sn, sf, w_tri, hc, V, N,
        ear_pinna_mask=ear_mask,
        hair_shell_verts=bob_pts,
        part_x_local=0.036,
        ear_tuck_sides=(True, True),
        n_guides=256,
        n_pts=20,
        seed=7,
    )
    guides = out["guides_world"]
    rep = out["report"]
    assert guides.shape == (256, 20, 3)
    assert np.all(np.isfinite(guides))
    assert rep["max_stretch_err_pct"] < 1e-3, f"Inextensibility violated: {rep['max_stretch_err_pct']}%"
    assert rep["root_to_scalp_mm"] == 0.0
    assert rep["front_mean_len_cm"] >= 20.0


def test_hair_params_and_cli_pluggable_model_selection():
    from typer.testing import CliRunner
    from moppet.cli import app
    from moppet.schema import HairParams

    hp = HairParams()
    assert hp.ref_edit_model == "nano_banana"
    assert hp.use_length_matrix_comb is True
    assert hp.use_pixal3d_shell is True

    runner = CliRunner()
    res = runner.invoke(app, ["models"])
    assert res.exit_code == 0
    assert "nano_banana" in res.stdout
    assert "moss" in res.stdout
    assert "pixal3d" in res.stdout
    assert "qwen_image_2_1" in res.stdout
