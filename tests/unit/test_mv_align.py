"""Unit tests for Vertical + Horizontal multi-view alignment (`mv_align.py`)."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from moppet.priors.mv_align import align_multiview_vh


def _make_synth_head(W: int, H: int, cx: int, cy: int, rx: int, ry: int, nose_side: int = 0) -> np.ndarray:
    im = np.full((H, W, 3), 120, dtype=np.uint8)
    cv2.ellipse(im, (cx, cy), (rx, ry), 0, 0, 360, (190, 170, 160), -1)
    if nose_side != 0:
        pts = np.array(
            [[cx + nose_side * rx, cy - 12], [cx + nose_side * (rx + 28), cy + 5], [cx + nose_side * rx, cy + 16]],
            dtype=np.int32,
        )
        cv2.fillPoly(im, [pts], (190, 170, 160))
    return im


def test_align_multiview_vh_centers_vertically_and_horizontally(tmp_path: Path):
    f_p = tmp_path / "front.png"
    r_p = tmp_path / "right.png"
    # Intentionally misaligned scale & offset between front and right!
    cv2.imwrite(str(f_p), _make_synth_head(512, 512, cx=230, cy=240, rx=90, ry=130, nose_side=0))
    cv2.imwrite(str(r_p), _make_synth_head(512, 512, cx=290, cy=280, rx=70, ry=105, nose_side=1))

    rep = align_multiview_vh(
        {"front": f_p, "right": r_p},
        tmp_path / "out",
        mode="head_nonhuman",
        canvas_size=512,
        mirror_left_from_right=True,
    )
    assert rep.passed_vh_gate is True
    assert rep.v_max_resid_px <= 4.0
    assert rep.h_max_center_err_px <= 3.0
    assert rep.h_profile_mirror_err_px <= 3.0
    assert Path(rep.verify_image).exists()
    assert (tmp_path / "out" / "left_aligned.png").exists()
