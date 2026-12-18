"""The fit can be told to ignore hair pixels that conflict with the other fit views."""

from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import CalibratedViewMask
from moppet.hair.pipeline_v3 import FitInputs, drop_unexplained_hair

CENTER = np.array([0.0, 0.0, 1.6])
RES, F = 128, 220.0


def _view(i: int, n: int = 5, shift_px: tuple[int, int] = (0, 0), radius: float = 0.12) -> CalibratedViewMask:
    a = 2 * np.pi * i / n
    c = CENTER + 1.5 * np.array([np.sin(a), -np.cos(a), 0.0])
    z = (CENTER - c) / np.linalg.norm(CENTER - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    t = -r @ c
    jj, ii = np.mgrid[0:RES, 0:RES]
    r_px = F * radius / np.sqrt(1.5**2 - radius**2)
    mask = (np.hypot(ii + 0.5 - RES / 2 - shift_px[0], jj + 0.5 - RES / 2 - shift_px[1]) <= r_px).astype(np.float32)
    k = np.array([[F, 0, RES / 2], [0, F, RES / 2], [0, 0, 1.0]])
    return CalibratedViewMask(name=f"v{i}", K=k, R=r, t=t, width=RES, height=RES, hair_mask=mask, skin_mask=np.zeros_like(mask))


def _inputs(views: list[CalibratedViewMask]) -> FitInputs:
    conf = [np.ones((RES, RES), np.float32) for _ in views]
    return FitInputs(views=views, refs=[None] * len(views), bares=[None] * len(views), gabor_xy=[None] * len(views), gabor_conf=conf)


def test_consistent_views_are_left_untouched() -> None:
    inp = _inputs([_view(i) for i in range(5)])
    before = [v.hair_mask.copy() for v in inp.views]

    removed = drop_unexplained_hair(inp, [v.hair_mask.copy() for v in inp.views], CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72)

    assert max(removed.values()) < 0.01
    for v, b in zip(inp.views, before):
        assert np.abs(v.hair_mask - b).sum() <= 0.01 * b.sum()


def test_pixels_no_shape_can_explain_are_removed_from_the_hair_mask_and_from_the_orientation_confidence() -> None:
    views = [_view(i) for i in range(5)]
    views[2] = _view(2, shift_px=(0, 14))                       # this view's silhouette is displaced downward
    inp = _inputs(views)
    fg = [v.hair_mask.copy() for v in views]
    area_before = float(views[2].hair_mask.sum())

    removed = drop_unexplained_hair(inp, fg, CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72)

    assert removed["v2"] > 0.2
    assert abs(float(inp.views[2].hair_mask.sum()) - area_before * (1 - removed["v2"])) < 1.0
    gone = (fg[2] > 0.5) & (inp.views[2].hair_mask < 0.5)
    assert gone.sum() > 0 and float(inp.gabor_conf[2][gone].max()) == 0.0
    assert float(inp.gabor_conf[2][inp.views[2].hair_mask > 0.5].min()) == 1.0


def test_with_fewer_than_three_views_nothing_is_dropped() -> None:
    inp = _inputs([_view(0, n=2), _view(1, n=2)])
    before = [v.hair_mask.copy() for v in inp.views]

    removed = drop_unexplained_hair(inp, [v.hair_mask.copy() for v in inp.views], CENTER)

    assert removed == {}
    assert all(np.array_equal(v.hair_mask, b) for v, b in zip(inp.views, before))
