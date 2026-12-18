"""The mouth cavity filter must work in any adapter's head frame."""
import numpy as np
import pytest

from moppet.stages.features import (
    FEATURE_GROUPS,
    _INNER_LIP,
    _reject_mouth_cavity_hits,
)


def _mouth() -> np.ndarray:
    points = np.zeros((478, 3))
    for loop in (FEATURE_GROUPS["lips"], _INNER_LIP):
        angle = np.arange(len(loop)) * (2 * np.pi / len(loop))
        points[list(loop)] = np.column_stack(
            (-0.025 * np.cos(angle), -0.08 + 0.012 * np.cos(angle) ** 2, 0.009 * np.sin(angle))
        )
    points[list(_INNER_LIP), 1] += 0.005
    return points


@pytest.mark.parametrize("scale", [0.6, 1.0, 1.4])
@pytest.mark.parametrize("offset", [(0, 0, 0), (0.03, 0.062, 1.55), (-0.02, -0.11, 1.45)])
def test_local_mouth_depth_keeps_chin_and_rejects_throat(scale, offset):
    points = _mouth()
    points[152] = (0.0, -0.055, -0.055)
    points[[78, 191, 14, 402, 40], 1] += 0.075
    hits = [True] * len(points)
    hits[288] = False
    _reject_mouth_cavity_hits(points * scale + offset, hits)
    assert set(np.flatnonzero(~np.asarray(hits))) == {78, 191, 14, 402, 40, 288}


def test_missing_anchors_do_not_promote_invalid_rays_or_guess_depth():
    points = _mouth()
    points[14, 1] += 0.09
    hits = [True] * len(points)
    hits[291] = False
    expected = hits.copy()
    _reject_mouth_cavity_hits(points, hits)
    assert hits == expected
    _reject_mouth_cavity_hits(points[:68], hits[:68])


def test_nonfinite_lip_depth_cannot_be_accepted_as_an_anchor():
    points = _mouth()
    points[13, 1] = np.nan
    points[0, 1] = np.inf
    hits = [True] * len(points)
    _reject_mouth_cavity_hits(points, hits)
    assert not hits[13] and not hits[0]
