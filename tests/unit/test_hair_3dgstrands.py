"""Unit tests for HairGS + 3DGStrands geometric & quaternion invariants."""
from __future__ import annotations

import numpy as np
from moppet.stages.hair_3dgstrands import _rotmat_to_quat_wxyz


def test_rotmat_to_quat_wxyz_roundtrip():
    rng = np.random.default_rng(7)
    d = rng.normal(size=(200, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    near_x = np.abs(d[:, 0]) > 0.9
    r_aux = np.zeros_like(d)
    r_aux[near_x, 1] = 1.0
    r_aux[~near_x, 0] = 1.0
    n = np.cross(d, r_aux)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    b = np.cross(d, n)
    R = np.stack([d, n, b], axis=2)

    q = _rotmat_to_quat_wxyz(R)
    assert q.shape == (200, 4)
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)

    # Verify quaternion maps local +X [1,0,0] back to strand tangent `d`!
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    col0 = np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], axis=1)
    np.testing.assert_allclose(col0, d, atol=1e-5)
