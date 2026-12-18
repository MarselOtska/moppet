"""Shape and topology checks on brow strips, with and without Blender adapters."""

from types import SimpleNamespace

import numpy as np
import pytest

from blender.brow_attachment import (
    _card_faces,
    _clearance,
    bind_brows,
    bind_surface,
    brow_layout,
    clamp_fallback,
)


def _guide(sign=1):
    x = sign * np.linspace(0.050, 0.010, 5)
    z = np.array([0.010, 0.015, 0.014, 0.012, 0.010])
    lower = np.stack([x, x * 0 - 0.016, z], axis=-1)
    return np.vstack([lower, lower + np.array([0, 0, 0.004])])


def _skin():
    # Forehead, hidden socket lining behind it and a degenerate triangle.
    vertices = []
    faces = []
    for y in (-0.006, -0.016):
        for x0 in (-0.055, 0.005):
            k = len(vertices)
            for dz in [0.005, 0.024]:
                for dx in [0.0, 0.05]:
                    vertices.append([x0 + dx, y + 0.1 * dx, dz])
            faces.extend([[k, k + 1, k + 3], [k, k + 3, k + 2]])
    return np.array(vertices), np.array([[0, 0, 0], *faces], int)


def _centre(sign):
    return np.array([sign * 0.030, 0.0, 0.0])


def test_layout_follows_bilateral_landmarks_and_uv_direction():
    left = brow_layout(_guide(), _centre(1), 1, 18, 4, 6)
    right = brow_layout(_guide(-1), _centre(-1), -1, 18, 4, 6)
    assert left.shape == (6, 4, 18, 2)
    np.testing.assert_allclose(left, right * [-1, 1])
    assert (np.diff(left[..., 0], axis=2) > 0).all()
    assert (left[:, -1, :, 1] > left[:, 0, :, 1]).all()
    # The upper arch must track a real shift, even with identical eye sockets.
    moved = brow_layout(_guide() + [0, 0, 0.0021], _centre(1), 1, 18, 4, 6)
    np.testing.assert_allclose(moved[..., 1] - left[..., 1], 0.0021)


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "fold", "swapped", "off_socket", "lid"])
def test_rejects_bad_or_misregistered_landmarks(bad):
    g = _guide()
    if bad == "shape":
        g = g[:9]
    elif bad == "nonfinite":
        g[3, 1] = np.nan
    elif bad == "fold":
        g[[0, 5]] = g[[1, 6]]
    elif bad == "swapped":
        g = np.roll(g, 5, axis=0)
    elif bad == "lid":
        g[:, 2] -= 0.012
    else:
        g[:, 0] += 0.025
    assert brow_layout(g, _centre(1), 1, 18, 4, 6) is None


def test_every_card_uses_anterior_skin_and_follows_linear_combinations():
    body, faces = _skin()
    layout = brow_layout(_guide(), _centre(1), 1, 18, 4, 6)
    binding = bind_surface(body, faces, layout, _centre(1), 0.04)
    assert binding is not None
    assert binding.triangles.min() >= 12 and binding.triangles.max() <= 15
    np.testing.assert_allclose(binding.bary.sum(1), 1.0)
    assert np.min(binding.bary) >= 0
    anchors = binding.sample(body)
    np.testing.assert_allclose(anchors[:, ::2], layout.reshape(-1, 2), atol=1e-9)
    gap = np.linalg.norm(binding.positions - anchors, axis=1)
    assert np.max(gap) < 0.00040 and np.min(gap) > 0.00009
    poses = np.zeros((3, *body.shape))
    poses[0, :8, 2] -= 0.012  # A hidden moving layer must never tug on a brow.
    poses[1, :, 2] = 0.15 * body[:, 0]
    poses[2, :, 1] = -0.001
    delta = binding.sample(poses)
    np.testing.assert_array_equal(delta[0], np.zeros_like(anchors))
    np.testing.assert_allclose(delta[1, :, 2], 0.15 * anchors[:, 0])
    np.testing.assert_allclose(binding.sample(poses[1] * 0.5 + poses[2]), delta[1] * 0.5 + delta[2])


class _Buffer:
    def __init__(self, data):
        self.data = np.asarray(data, dtype="f")

    def __len__(self):
        return len(self.data)

    def foreach_get(self, name, dest):
        assert name == "co"
        dest[:] = self.data.ravel()


def _fixture():
    body, faces = _skin()
    basis = SimpleNamespace(name="Basis", data=_Buffer(body))
    key = SimpleNamespace(name="browInnerUp", data=_Buffer(body + [0, 0, 0.004]), relative_key=basis)
    keys = SimpleNamespace(key_blocks=[basis, key], use_relative=True)
    mesh = SimpleNamespace(data=SimpleNamespace(shape_keys=keys))
    obj = SimpleNamespace(data=SimpleNamespace(vertices=_Buffer(np.zeros((864, 3)))))
    sides = {"left": 1, "right": -1}
    blocks = [(s, np.arange(i * 72, (i + 1) * 72).reshape(4, 18)) for i, s in enumerate(list(sides) * 6)]
    sockets = {s: {"center": _centre(d)} for s, d in sides.items()}
    guides = {s: _guide(d) for s, d in sides.items()}
    return obj, mesh, faces, blocks, sockets, guides


def test_both_brows_preserve_vertex_order_when_bmesh_blocks_are_interleaved(monkeypatch):
    results = {}

    def record(_obj, _keys, pos, changes, report):
        results.update(pos=pos, changes=changes)

    monkeypatch.setattr("blender.brow_attachment.write_attachment", record)
    args = _fixture()
    report = {}
    assert bind_brows(*args, report)
    assert report["route"] == "brow_surface"
    assert report["sections"]["left"]["layers"] == 6
    assert results["changes"].shape == (1, 864, 3)
    np.testing.assert_allclose(results["changes"][0, :, 2], 0.004, atol=1e-8)
    for side, indices in args[3]:
        assert (np.sign(results["pos"][indices, 0]) == (1 if side == "left" else -1)).all()


@pytest.mark.parametrize("bad", ["guide", "support", "index", "parent", "missing"])
def test_failure_is_atomic_and_reports_fallback(bad):
    obj, mesh, faces, blocks, sockets, guides = _fixture()
    if bad == "guide":
        guides.pop("right")
    elif bad == "support":
        faces = faces[faces.min(axis=1) >= 12]
    elif bad == "index":
        blocks[-1][1][0, 0] = 0
    elif bad == "parent":
        mesh.data.shape_keys.key_blocks[1].relative_key = None
    else:
        mesh.data.shape_keys = None
    report = {}
    # The double has no mesh writer. A partial edit would also fail this test.
    assert not bind_brows(obj, mesh, faces, blocks, sockets, guides, report)
    assert report["route"] == "nearest" and report["reason"]
    assert not obj.data.vertices.data.any()


def test_fallback_clamps_every_strip_at_its_own_height():
    class Normal:
        length = 1.0

        def normalized(self):
            return np.array([0.0, -1.0, 0.0])

    tree = SimpleNamespace(find_nearest=lambda p: (np.zeros(3), Normal(), 0, 0))
    strips = []
    for side in ("left", "right"):
        for layer in range(6):
            pairs = [(SimpleNamespace(co=np.array([0.0, y, 0.0])), j) for j, y in enumerate([0.01, -0.01])]
            strips.append((side, 2, pairs, 0.00014 + layer * 0.00004))
    clamp_fallback(strips, tree)
    for _, _, pairs, lift in strips:
        np.testing.assert_allclose([p.co[1] for p, _ in pairs], [-lift, -lift - 0.00042])


def test_crossing_under_strip_is_corrected_between_well_seated_endpoints():
    # A peaked forehead crosses the lower chord without either of its
    # endpoints entering the skin. Its peak is just outside the card.
    card = np.array([[-2, -0.1, 0], [2, -0.1, 0], [0, -0.1, 2]]) * 0.001
    skin = np.array([[0, -1, -1], [-2, 0, 1], [2, 0, 1]]) * 0.001
    face = np.array([[0, 1, 2]])
    lift = _clearance(skin, face, card, face)
    np.testing.assert_allclose(lift, 0.00045, atol=1e-10)
    card[:, 1] -= lift
    np.testing.assert_allclose(_clearance(skin, face, card, face), 0, atol=1e-12)


def test_clearance_cannot_raise_an_unrelated_neighbour():
    base = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]]) * 0.001
    positions = np.vstack((base, base + [0.003, 0, 0]))
    skin = base * 0.5 - [0, 0.0002, 0]
    faces = np.array([[0, 1, 2]])
    cards = np.vstack((faces, faces + 3))
    lift = _clearance(skin, faces, positions, cards)
    np.testing.assert_allclose(lift[:3], 0.00025)
    np.testing.assert_array_equal(lift[3:], 0.0)


def test_curvature_envelope_covers_both_quad_diagonals():
    faces = _card_faces(np.arange(6).reshape(2, 3))
    assert faces.shape == (8, 3)
    assert set(map(tuple, np.sort(faces, axis=1))) == {
        (0, 1, 3), (0, 1, 4), (0, 3, 4), (1, 3, 4),
        (1, 2, 4), (1, 2, 5), (1, 4, 5), (2, 4, 5),
    }
