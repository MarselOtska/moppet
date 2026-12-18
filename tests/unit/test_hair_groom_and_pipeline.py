"""Canonical groom container (lossless save/load, validation) and the general reconstruction configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from moppet.hair.groom import CanonicalGroom, load_groom, save_groom, validate_groom
from moppet.hair.pipeline_v3 import reconstruction_config_for


def _groom(n_guides: int = 6, n_strands: int = 40, n_ctrl: int = 8, n_pts: int = 16) -> CanonicalGroom:
    rng = np.random.default_rng(3)
    roots = rng.normal(size=(n_guides, 3)).astype(np.float32) * 0.05 + np.array([0, 0, 1.6], np.float32)
    ctrl = roots[:, None, :] + np.cumsum(rng.normal(size=(n_guides, n_ctrl, 3)).astype(np.float32) * 0.01, axis=1)
    ctrl[:, 0] = roots
    idx = rng.integers(0, n_guides, size=(n_strands, 3)).astype(np.int32)
    w = rng.random((n_strands, 3)).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    strands = (roots[idx[:, 0]][:, None, :] + np.cumsum(rng.normal(size=(n_strands, n_pts, 3)).astype(np.float32) * 0.004, axis=1)).astype(np.float32)
    return CanonicalGroom(
        guide_ctrl=ctrl, guide_roots=roots, guide_normals=rng.normal(size=(n_guides, 3)).astype(np.float32),
        guide_uv=rng.random((n_guides, 2)).astype(np.float32), strands=strands, child_guide_idx=idx, child_guide_w=w,
        strand_layer=rng.integers(0, 4, size=n_strands).astype(np.uint8),
        meta={"case": "demo", "fit_views": ["front"], "units": "metre", "seed": 2026},
    )


def test_a_groom_survives_save_and_load_without_losing_a_bit_or_an_attribute(tmp_path: Path) -> None:
    g = _groom()

    save_groom(g, tmp_path / "groom")
    back = load_groom(tmp_path / "groom")

    for name in ("guide_ctrl", "guide_roots", "guide_normals", "guide_uv", "strands", "child_guide_idx", "child_guide_w", "strand_layer"):
        a, b = getattr(g, name), getattr(back, name)
        assert a.dtype == b.dtype and a.shape == b.shape, name
        np.testing.assert_array_equal(a, b)
    assert back.meta == g.meta
    assert (tmp_path / "groom.npz").exists() and (tmp_path / "groom.json").exists()


def test_a_valid_groom_has_no_problems() -> None:
    assert validate_groom(_groom()) == []


def test_validation_reports_nan_points_detached_guide_roots_and_bad_bindings() -> None:
    g = _groom()
    g.strands[3, 5, 1] = np.nan
    g.guide_ctrl[2, 0] += 0.004                     # first control point no longer on its root: 4 mm
    g.child_guide_idx[7, 1] = 99                    # index past the last guide
    g.child_guide_w[9] = (0.5, 0.2, 0.1)            # weights do not sum to one

    problems = validate_groom(g)

    assert any("NaN" in p and "strands" in p for p in problems)
    assert any("root" in p and "guide" in p and "1 " in p for p in problems)
    assert any("child_guide_idx" in p for p in problems)
    assert any("child_guide_w" in p for p in problems)


def test_validation_reports_mismatched_array_lengths() -> None:
    g = _groom()
    g.strand_layer = g.strand_layer[:-1]

    assert any("strand_layer" in p for p in validate_groom(g))


def test_the_reconstruction_configuration_depends_only_on_the_inferred_hairstyle_class() -> None:
    draped = reconstruction_config_for("draped")
    layered = reconstruction_config_for("medium_layered")
    spiky = reconstruction_config_for("spiky_short")

    assert draped == layered
    assert spiky.sculpt.tip_radius_m < draped.sculpt.tip_radius_m
    assert spiky.n_meso_clumps > draped.n_meso_clumps
    assert (draped.n_guides, draped.n_ctrl, draped.n_strands, draped.n_points) == (2048, 8, 125_000, 16)
    assert draped.far_air_dilate_px == spiky.far_air_dilate_px
    with pytest.raises(TypeError):
        reconstruction_config_for("draped", character="vela_marr")  # type: ignore[call-arg]


def _scalp_arrays() -> dict:
    return {
        "head_center": np.zeros(3, np.float32), "scalp_verts_world": np.zeros((4, 3), np.float32),
        "scalp_normals_world": np.zeros((4, 3), np.float32), "scalp_uv": np.zeros((4, 2), np.float32),
        "scalp_prob": np.ones(4, np.float32), "scalp_faces": np.zeros((2, 3), np.int32),
        "scalp_tri_weights": np.full(2, 0.5, np.float32), "full_vert_is_scalp": np.ones(4, bool),
        "full_face_is_scalp": np.ones(2, bool), "uv_occupancy_grid": np.zeros((8, 8), np.float32),
        "ear_pinna_mask": np.zeros(4, bool), "gender": np.array("male"),
    }


def test_a_scalp_file_is_loaded_without_executing_pickled_content(tmp_path: Path) -> None:
    from moppet.hair.pipeline_v3 import load_canonical_scalp

    np.savez(tmp_path / "scalp.npz", **_scalp_arrays())
    scalp = load_canonical_scalp(tmp_path / "scalp.npz")
    assert scalp.gender == "male" and scalp.uv_resolution == 8 and scalp.hairline_feather.shape == (4,)

    np.savez(tmp_path / "pickled.npz", **{**_scalp_arrays(), "scalp_prob": np.array([{"not": "an array"}], dtype=object)})
    with pytest.raises(ValueError, match="[Pp]ickle"):
        load_canonical_scalp(tmp_path / "pickled.npz")


def test_fitting_refuses_a_development_validation_view_before_reading_anything(tmp_path: Path) -> None:
    from moppet.hair.pipeline_v3 import load_fit_inputs

    case = {"name": "demo", "views": {"front": {"split": "fit"}, "rear": {"split": "dev_validation"}}}

    with pytest.raises(ValueError, match="must not be used for fitting"):
        load_fit_inputs(case, ["rear"], root=tmp_path)
