"""Colour conversions and CIEDE2000 used by the hair benchmark, against published reference values."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.color import ciede2000, linear_to_srgb, srgb_to_lab, srgb_to_linear

# Sharma, Wu, Dalal, "The CIEDE2000 color-difference formula: implementation notes, supplementary test
# data, and mathematical observations" (2005), Table 1: (L1, a1, b1, L2, a2, b2, dE00).
SHARMA = [
    (50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425),
    (50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615),
    (50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412),
    (50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669),
    (50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0010, -2.4900, 4.8045),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461),
    (50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065),
    (50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492),
    (50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977),
    (50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030),
    (50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000),
    (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
    (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
    (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
    (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645),
    (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
    (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
    (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
    (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
    (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
    (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082),
]


def test_ciede2000_reproduces_the_published_sharma_test_pairs() -> None:
    data = np.asarray(SHARMA, dtype=np.float64)

    de = ciede2000(data[:, 0:3], data[:, 3:6])

    assert de.shape == (len(SHARMA),)
    np.testing.assert_allclose(de, data[:, 6], atol=1.5e-4)


def test_ciede2000_is_symmetric_and_zero_for_identical_colours() -> None:
    data = np.asarray(SHARMA, dtype=np.float64)

    np.testing.assert_allclose(ciede2000(data[:, 3:6], data[:, 0:3]), ciede2000(data[:, 0:3], data[:, 3:6]), atol=1e-9)
    np.testing.assert_allclose(ciede2000(data[:, 0:3], data[:, 0:3]), 0.0, atol=1e-9)


def test_srgb_transfer_function_is_the_piecewise_iec_curve_not_gamma_2_2() -> None:
    x = np.array([0.0, 0.04045, 0.5, 1.0])

    lin = srgb_to_linear(x)

    np.testing.assert_allclose(lin, [0.0, 0.04045 / 12.92, 0.21404114048223255, 1.0], atol=1e-9)
    assert abs(lin[2] - 0.5**2.2) > 3e-3
    # The standard's rounded constants leave a 3e-8 step at the knee, so the round trip is exact only to 1e-7.
    np.testing.assert_allclose(linear_to_srgb(lin), x, atol=1e-7)


@pytest.mark.parametrize(
    "rgb,lab",
    [
        ((1.0, 1.0, 1.0), (100.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (53.2408, 80.0925, 67.2032)),
        ((0.0, 1.0, 0.0), (87.7347, -86.1827, 83.1793)),
        ((0.0, 0.0, 1.0), (32.2970, 79.1875, -107.8602)),
    ],
)
def test_srgb_to_lab_uses_d65_and_matches_reference_primaries(rgb: tuple, lab: tuple) -> None:
    np.testing.assert_allclose(srgb_to_lab(np.asarray(rgb, dtype=np.float64)), lab, atol=0.02)


def test_srgb_to_lab_accepts_8_bit_images_and_keeps_their_shape() -> None:
    img = np.zeros((2, 3, 3), dtype=np.uint8)
    img[0, 0] = (255, 255, 255)

    lab = srgb_to_lab(img)

    assert lab.shape == (2, 3, 3) and lab.dtype == np.float64
    np.testing.assert_allclose(lab[0, 0], (100.0, 0.0, 0.0), atol=1e-3)
    np.testing.assert_allclose(lab[1, 2], (0.0, 0.0, 0.0), atol=1e-9)
