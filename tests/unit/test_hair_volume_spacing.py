"""Voxel grid geometry of the hair acceptance volume: the grid is not cubic, so one spacing does not fit all axes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from moppet.hair.hair_engine_v3 import grid_spacing_m, voxel_indices_to_world
from moppet.hair.pipeline_v3 import apply_config_overrides, reconstruction_config_for

# The engine's own box: fixed offsets around the scalp midpoint (hair_engine_v3.build_multiview_hair_volume_v3).
BMIN = np.array([-0.190, -0.205, -0.260])
BMAX = np.array([0.190, 0.205, 0.165])
R = 128


def test_grid_spacing_differs_per_axis_for_the_engines_box() -> None:
    np.testing.assert_allclose(grid_spacing_m(BMIN, BMAX, R) * 1000.0, [2.992, 3.228, 3.346], atol=1e-3)


def test_per_axis_mapping_puts_the_first_and_last_voxel_on_the_box_corners() -> None:
    idx = np.array([[0, 0, 0], [R - 1, R - 1, R - 1]])

    pts = voxel_indices_to_world(idx, BMIN, BMAX, R, mode="per_axis")

    np.testing.assert_allclose(pts[0], BMIN, atol=1e-12)
    np.testing.assert_allclose(pts[1], BMAX, atol=1e-12)


def test_the_legacy_isotropic_mapping_misplaces_the_far_corner_by_centimetres() -> None:
    pts = voxel_indices_to_world(np.array([[R - 1, R - 1, R - 1]]), BMIN, BMAX, R, mode="isotropic")

    assert pts[0, 0] - BMAX[0] == pytest.approx(0.025, abs=0.001)       # 2.5 cm too far in x
    assert BMAX[2] - pts[0, 2] == pytest.approx(0.020, abs=0.001)       # 2.0 cm too low in z


def test_a_distance_transform_with_per_axis_spacing_measures_true_metres() -> None:
    occ = np.zeros((8, 8, 8), bool)
    occ[:, :, :3] = True                                                 # a slab filling z-index 0..2
    sp = grid_spacing_m(BMIN, BMAX, R)

    true = ndimage.distance_transform_edt(~occ, sampling=tuple(sp))
    legacy = ndimage.distance_transform_edt(~occ, sampling=float(sp.mean()))

    assert true[4, 4, 6] == pytest.approx(4 * sp[2])                     # four voxel layers above the slab
    assert legacy[4, 4, 6] == pytest.approx(4 * sp.mean())
    assert true[4, 4, 6] - legacy[4, 4, 6] > 0.0006                      # the legacy distance is 0.6 mm short over 13 mm


def test_configuration_overrides_are_typed_and_reject_unknown_fields() -> None:
    cfg = reconstruction_config_for("draped")
    assert cfg.voxel_spacing == "isotropic"                              # G0 keeps the legacy behaviour

    out = apply_config_overrides(cfg, {"voxel_spacing": "per_axis", "n_strands": "50000", "far_air_dilate_px": "30"})

    assert (out.voxel_spacing, out.n_strands, out.far_air_dilate_px) == ("per_axis", 50000, 30)
    assert cfg.n_strands == 125_000                                      # the original is untouched
    with pytest.raises(KeyError, match="no_such_field"):
        apply_config_overrides(cfg, {"no_such_field": "1"})


def test_boolean_overrides_read_the_word_not_its_truthiness() -> None:
    cfg = reconstruction_config_for("draped")
    assert cfg.drop_unexplained_hair is False

    assert apply_config_overrides(cfg, {"drop_unexplained_hair": "true"}).drop_unexplained_hair is True
    assert apply_config_overrides(cfg, {"drop_unexplained_hair": "false"}).drop_unexplained_hair is False
    with pytest.raises(ValueError, match="true or false"):
        apply_config_overrides(cfg, {"drop_unexplained_hair": "maybe"})
