"""Plan V4 A00 controls: synthetic eyes and skin with known defects (malformed iris CB-06, seam/band CB-03).

A well-formed fixture must pass and each single-defect variant must fail for its own reason.
"""

from __future__ import annotations

import numpy as np
import pytest

from moppet.aaa2027.v4 import geom_metrics as gm

FWD = np.array([0.0, -1.0, 0.0])


def _polar_sphere(radius_fn, n_t: int = 64, n_p: int = 96):
    """Closed sphere with its pole on the forward axis (-Y); radius_fn(theta) in metres, theta from forward.
    UVs are polar round the forward pole (u, v = 0.5 + 0.5 * theta/pi * (cos phi, sin phi))."""
    th = np.linspace(0, np.pi, n_t + 1)
    ph = np.linspace(0, 2 * np.pi, n_p, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(P), -np.cos(T), np.sin(T) * np.sin(P)], -1)
    v = (d * radius_fn(T)[..., None]).reshape(-1, 3)
    uv = np.stack([0.5 + 0.5 * T / np.pi * np.cos(P), 0.5 + 0.5 * T / np.pi * np.sin(P)], -1).reshape(-1, 2)
    idx = np.arange(len(v)).reshape(n_t + 1, n_p)
    f = []
    for i in range(n_t):
        for j in range(n_p):
            a, b, c, e = idx[i, j], idx[i, (j + 1) % n_p], idx[i + 1, j], idx[i + 1, (j + 1) % n_p]
            f += [[a, c, b], [b, c, e]]
    f = np.array(f)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # orient outward
    cen = v[f].mean(1)
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (nrm * cen).sum(1) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f, uv


def _iris_tex(pupil_px=(16, 16), center_px=(256, 256), size=512):
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(xx - 255.5, yy - 255.5)
    img = np.where(r[..., None] < 46, 0.35, 0.85) * np.ones(3)
    pe = ((xx - center_px[0] + 0.5) / pupil_px[0]) ** 2 + ((yy - center_px[1] + 0.5) / pupil_px[1]) ** 2 < 1
    img[pe] = 0.02
    return img


def _eye(bulge=0.0012, iris_r=0.0118, tex=None, flip_shell=False):
    shell = _polar_sphere(lambda t: 0.012 + bulge * np.clip(np.cos(t), 0, None) ** 6)
    sv, sf, _ = shell
    iv, i_f, iuv = _polar_sphere(lambda t: iris_r + 0 * t)
    if flip_shell:
        sf = sf[:, ::-1]
    return gm.eye_assembly(sv, sf, iv, i_f, iuv, _iris_tex() if tex is None else tex, FWD, n_samples=120_000)


@pytest.fixture(scope="module")
def good():
    return _eye()


def test_well_formed_eye_passes_with_known_values(good):
    v = gm.eye_pair_well_formed(good, good)
    assert v["well_formed"], v["failures"]
    assert good["pupil_axis_deg"] < 1.0
    assert good["pupil_rim_cv"] < 0.05
    # pupil 16 px of 512 -> theta = 11.25 deg on an 11.8 mm shell -> 2.30 mm
    assert good["pupil_radius_mm"] == pytest.approx(11.8 * np.sin(np.radians(11.25)), abs=0.15)
    assert good["cornea_protrusion_mm"] == pytest.approx(1.2, abs=0.15)
    assert good["iris_outside_shell_mm"] == 0.0


@pytest.mark.parametrize("variant, reason", [
    ({"tex": _iris_tex(pupil_px=(16, 34))}, "not circular"),
    ({"tex": _iris_tex(center_px=(256 + 60, 256))}, "pupil axis"),
    ({"iris_r": 0.0126}, "outside the corneal shell"),
    ({"bulge": -0.0012}, "no corneal protrusion"),
    ({"flip_shell": True}, "inverted winding"),
])
def test_each_malformed_iris_variant_fails_for_its_reason(good, variant, reason):
    bad = _eye(**variant)
    v = gm.eye_pair_well_formed(bad, good)
    assert not v["well_formed"]
    assert any(reason in f for f in v["failures"]), v["failures"]


def test_missing_eye_and_mismatched_pupils_fail(good):
    assert "left: eye parts missing" in gm.eye_pair_well_formed(None, good)["failures"]
    big = _eye(tex=_iris_tex(pupil_px=(24, 24)))
    assert any("pupil radius ratio" in f for f in gm.eye_pair_well_formed(big, good)["failures"])


# --- skin seam and band -------------------------------------------------------------------------------

def _cylinder(n_a: int = 64, n_z: int = 40, r: float = 0.06, h: float = 0.2):
    """Open cylinder with a UV seam at angle 0: the duplicated column carries u = 0.02 and u = 0.98.
    UVs stay inside [0.02, 0.98] so no sample lands on the REPEAT wrap."""
    a = np.linspace(0, 2 * np.pi, n_a + 1)
    z = np.linspace(0, h, n_z + 1)
    A, Z = np.meshgrid(a, z, indexing="ij")
    v = np.stack([r * np.cos(A), r * np.sin(A), Z], -1).reshape(-1, 3)
    v[np.isclose(A.ravel(), 2 * np.pi)] = v[np.isclose(A.ravel(), 0)]  # exact same positions on the seam
    uv = 0.02 + 0.96 * np.stack([A / (2 * np.pi), Z / h], -1).reshape(-1, 2)
    return v, uv


def _tex(fn, size=256):
    yy, xx = np.mgrid[:size, :size]
    return np.clip(fn((xx + 0.5) / size, (yy + 0.5) / size), 0, 1)[..., None] * np.array([0.9, 0.62, 0.5])


def test_smooth_skin_passes_seam_and_band():
    v, uv = _cylinder()
    r = gm.albedo_continuity(v, uv, _tex(lambda u, t: 0.8 + 0.1 * t))
    assert r["seam_de"]["n"] > 0
    assert r["seam_de"]["max"] < 0.5
    assert r["band_de"]["max"] < 1.5


def test_mismatched_seam_fails():
    v, uv = _cylinder()
    r = gm.albedo_continuity(v, uv, _tex(lambda u, t: 0.65 + 0.25 * u))
    assert r["seam_de"]["p99"] > 3.0


def test_painted_band_fails_and_is_located():
    v, uv = _cylinder()
    r = gm.albedo_continuity(v, uv, _tex(lambda u, t: 0.75 + 0.15 * ((t > 0.45) & (t < 0.52))))
    assert r["band_de"]["max"] > 4.0
    z_lo, z_hi = ((np.array([0.45, 0.52]) - 0.02) / 0.96) * 0.2
    assert z_lo - 0.01 < r["band_worst_position"][2] < z_hi + 0.01


def test_region_mask_limits_scope():
    v, uv = _cylinder()
    tex = _tex(lambda u, t: 0.75 + 0.15 * ((t > 0.45) & (t < 0.52)))
    low = v[:, 2] < 0.05
    assert gm.albedo_continuity(v, uv, tex, low)["band_de"]["max"] < 1.5
