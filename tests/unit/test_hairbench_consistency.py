"""Reference-set consistency: can each view's silhouette be explained by the other views and the fitted head?"""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.camera import Camera
from moppet.hairbench.consistency import calibration_agreement, leave_one_out_hull_violation


def _look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = (target - center) / np.linalg.norm(target - center)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return r, -r @ center


CENTER = np.array([0.0, 0.0, 1.6])


def _ring(n: int = 5, res: int = 128, f: float = 220.0) -> dict[str, Camera]:
    cams = {}
    for i in range(n):
        a = 2 * np.pi * i / n
        r, t = _look_at(CENTER + 1.5 * np.array([np.sin(a), -np.cos(a), 0.0]), CENTER)
        cams[f"v{i}"] = Camera(K=np.array([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1.0]]), R=r, t=t, width=res, height=res)
    return cams


def _ball_mask(cam: Camera, radius: float = 0.12, shift_px: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Exact silhouette of a sphere at CENTER (pixel centres inside the projected disc, small-angle exact enough)."""
    uv, z = cam.project(CENTER[None])
    jj, ii = np.mgrid[0:cam.height, 0:cam.width]
    r_px = cam.K[0, 0] * radius / np.sqrt(z[0] ** 2 - radius**2)
    d = np.hypot(ii + 0.5 - uv[0, 0] - shift_px[0], jj + 0.5 - uv[0, 1] - shift_px[1])
    return (d <= r_px).astype(np.float32)


def test_consistent_views_of_one_object_have_no_unexplained_silhouette_and_nobody_is_blamed() -> None:
    cams = _ring()
    masks = {n: _ball_mask(c) for n, c in cams.items()}

    v = leave_one_out_hull_violation(cams, masks, masks, center=CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72)

    assert set(v) == set(cams)
    assert max(x["unexplained"]["value"] for x in v.values()) < 0.01
    assert max(abs(x["blame"]) for x in v.values()) < 0.01


def test_a_displaced_view_is_unexplained_itself_and_is_the_one_blamed_for_the_others() -> None:
    cams = _ring()
    masks = {n: _ball_mask(c) for n, c in cams.items()}
    masks["v2"] = _ball_mask(cams["v2"], shift_px=(0, 14))       # 14 px down: about 9.5 cm at this distance

    v = leave_one_out_hull_violation(cams, masks, masks, center=CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72)

    # Its own silhouette cannot be explained by the four good views ...
    assert v["v2"]["unexplained"]["value"] > 0.2
    assert v["v2"]["unexplained"]["den"] == int((masks["v2"] > 0.5).sum())
    # ... and it also carves away part of the object for every other view, so their raw violations are
    # large too. What singles it out is that leaving it out as well repairs all of them.
    assert min(v[n]["unexplained"]["value"] for n in v if n != "v2") > 0.2
    assert max(v, key=lambda n: v[n]["blame"]) == "v2"
    assert v["v2"]["blame"] > 0.2
    assert max(v[n]["blame"] for n in v if n != "v2") < 0.05


def test_only_the_region_of_interest_is_scored_but_the_whole_foreground_carves() -> None:
    cams = _ring()
    fg = {n: _ball_mask(c, radius=0.12) for n, c in cams.items()}
    hair = {n: _ball_mask(c, radius=0.06) for n, c in cams.items()}     # a smaller region inside the foreground

    v = leave_one_out_hull_violation(cams, fg, hair, center=CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72)

    assert all(x["unexplained"]["den"] == int((hair[n] > 0.5).sum()) for n, x in v.items())
    assert max(x["unexplained"]["value"] for x in v.values()) == 0.0


def test_calibration_agreement_counts_skin_outside_the_head_and_head_outside_the_reference() -> None:
    skin = np.zeros((20, 20), np.float32)
    skin[5:15, 5:15] = 1.0                                   # 100 px of reference skin
    bare = np.zeros((20, 20), bool)
    bare[5:15, 7:17] = True                                  # fitted head sits 2 px to the right: 100 px
    ref_fg = skin.copy()

    a = calibration_agreement(visible_skin=skin, bare_foreground=bare, ref_foreground=ref_fg)

    assert (a["skin_outside_head"]["num"], a["skin_outside_head"]["den"]) == (20, 100)
    assert (a["head_outside_reference"]["num"], a["head_outside_reference"]["den"]) == (20, 100)
    assert a["skin_outside_head"]["value"] == pytest.approx(0.2)


def test_the_unexplained_pixels_can_be_returned_as_a_mask_that_matches_the_count() -> None:
    cams = _ring()
    masks = {n: _ball_mask(c) for n, c in cams.items()}
    masks["v2"] = _ball_mask(cams["v2"], shift_px=(0, 14))

    v = leave_one_out_hull_violation(cams, masks, masks, center=CENTER, half_extent=(0.25, 0.25, 0.25), grid_res=72, return_masks=True)

    m = v["v2"]["unexplained_mask"]
    assert m.dtype == bool and m.shape == masks["v2"].shape
    assert int(m.sum()) == v["v2"]["unexplained"]["num"]
    assert not (m & ~(masks["v2"] > 0.5)).any()
