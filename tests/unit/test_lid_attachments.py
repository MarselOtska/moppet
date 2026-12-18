"""Regression fixtures for animated lash cards, in the same frame as the head."""

from types import SimpleNamespace

import numpy as np
import pytest
from blender.lid_attachments import bind_lashes, bind_section, trace_rim, write_attachment


def _socket():
    # A foreground lid edge, a recessed wet margin and two outer skin rows.
    xs = np.linspace(-0.012, 0.012, 25)
    rows = [(-0.007, 0.003), (-0.011, 0.0035), (-0.012, 0.008)]
    points = []
    cells = []
    for sign in (-1, 1):
        for k, (depth, height) in enumerate(rows):
            first = len(points)
            points.extend([[u, depth, height * sign] for u in xs])
            if k:
                for i in range(first, first + len(xs) - 1):
                    j = i - len(xs)
                    cells.extend([[i, j, i + 1], [j, j + 1, i + 1]])
    guides = {
        key: [[u, -0.003, sign * 0.003] for u in xs]
        for key, sign in (("upper", 1), ("lower", -1))
    }
    base = np.array(points)
    blink = np.zeros_like(base)
    blink[base[:, 2] > 0, 2] = -0.0068
    return base, np.array(cells), guides, blink


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("upper", [True, False])
def test_trace_uses_anterior_roll_and_matching_lid(upper, sign):
    points, cells, guides, blink = _socket()
    rim = trace_rim(points, cells, np.zeros(3), guides, upper, 13, sign, blink)
    assert rim is not None
    x = rim.sample(points)
    assert (np.diff(x[:, 0]) * sign > 0).all()
    assert np.allclose(x[:, 1], -0.011)
    assert np.allclose(x[:, 2], 0.0035 if upper else -0.0035)
    assert np.allclose(rim.sample(blink)[:, 2], -0.0068 if upper else 0.0)


@pytest.mark.parametrize("mode", ["no_guide", "reversed", "partial", "bad_number", "missing_skin"])
def test_invalid_guide_never_attaches_to_arbitrary_skin(mode):
    points, cells, guides, blink = _socket()
    if mode == "no_guide":
        guides.pop("lower")
    elif mode == "reversed":
        guides["lower"], guides["upper"] = guides["upper"], guides["lower"]
    elif mode == "partial":
        guides["upper"] = guides["upper"][:3]
    elif mode == "bad_number":
        guides["lower"][4][0] = np.nan
    else:
        cells = cells[np.all(points[cells, 0] > -0.003, axis=1)]
    assert trace_rim(points, cells, np.zeros(3), guides, True, 18, -1, blink) is None


def test_all_vertices_in_a_lash_column_move_with_its_root():
    points, cells, guides, blink = _socket()
    rim = trace_rim(points, cells, np.zeros(3), guides, True, 16, 1, blink)
    original = rim.sample(points)[None] + np.array([
        [0.0, 0.0, 0.0], [0.0, -0.0010, 0.0], [0.0, -0.0020, 0.0004], [0.0, -0.0025, 0.001],
    ])[:, None]
    zeros = np.zeros_like(blink)
    lateral = np.broadcast_to([0.00025, 0, 0], blink.shape)
    rest, motions = bind_section(rim, points, np.stack([zeros, blink, lateral]), original, layer=0)
    assert np.allclose(motions[0], 0)
    assert np.allclose(motions[1, 0], rim.sample(blink))
    assert np.allclose(motions[2], [0.00025, 0, 0])
    lengths = np.linalg.norm(np.diff(original, axis=0), axis=-1)
    for posed in [rest, rest + motions[1]]:
        assert np.allclose(np.linalg.norm(np.diff(posed, axis=0), axis=-1), lengths, atol=1e-9)
    assert np.all((rest + motions[1])[-1, :, 2] < rest[-1, :, 2])


def test_missing_keys_fall_back_before_mutating_mesh():
    body = SimpleNamespace(data=SimpleNamespace(shape_keys=None))
    assert not bind_lashes(None, body, [], [], {}, {})


class _Coordinates:
    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, dtype=np.float32)

    def __len__(self):
        return len(self.xyz)

    def foreach_get(self, name, dst):
        assert name == "co"
        dst[:] = self.xyz.ravel()

    def foreach_set(self, name, src):
        assert name == "co"
        self.xyz[:] = src.reshape(-1, 3)


def test_non_basis_parent_is_explicitly_reported_before_attachment():
    # Blender evaluates X - parent, but 5.3 exports X - Basis for the body.
    base = SimpleNamespace(name="Basis")
    parent = SimpleNamespace(name="parent", relative_key=base)
    child = SimpleNamespace(name="child", relative_key=parent)
    keys = SimpleNamespace(key_blocks=[base, parent, child], use_relative=True)
    body = SimpleNamespace(data=SimpleNamespace(shape_keys=keys))
    report = {}
    assert not bind_lashes(None, body, [], [("left", True, np.arange(5))], {}, {}, report)
    assert report["reason"] == "non_basis_relative_key"
    assert report["sections"]["left_upper"] == "nearest"


def test_report_distinguishes_an_untraced_lid_from_atomic_fallback():
    points, cells, guides, blink = _socket()
    base = SimpleNamespace(name="Basis", data=_Coordinates(points))
    key = SimpleNamespace(name="blink", data=_Coordinates(points + blink), relative_key=base)
    keys = SimpleNamespace(key_blocks=[base, key], use_relative=True)
    body = SimpleNamespace(data=SimpleNamespace(shape_keys=keys))
    sections = [("left", True, np.arange(26).reshape(2, 13)), ("right", False, np.arange(26, 52).reshape(2, 13))]
    cards = _Coordinates(np.zeros((52, 3)))
    obj = SimpleNamespace(data=SimpleNamespace(vertices=cards))
    report = {}
    assert not bind_lashes(
        obj, body, cells, sections, {"left": {"center": [0, 0, 0]}}, {"left": guides}, report,
    )
    assert report["route"] == "nearest"
    assert report["reason"] == "right_lower:invalid_socket"
    assert report["sections"] == {
        "left_upper": "nearest", "left_lower": "absent",
        "right_upper": "absent", "right_lower": "nearest",
    }
    assert report["omitted_keys"] is None
    assert not cards.xyz.any()


def test_small_omissions_identified_by_name_and_threshold():
    points = np.array([[0, 0, 1.5], [0.1, 0, 1.4]])
    wrote = {}

    def add(name, *, from_mix):
        assert not from_mix
        wrote[name] = SimpleNamespace(data=_Coordinates(np.zeros_like(points)))
        return wrote[name]

    data = SimpleNamespace(vertices=_Coordinates(points), update=lambda: None)
    obj = SimpleNamespace(data=data, shape_key_add=add)
    keys = [SimpleNamespace(name=n) for n in ("Basis", "blink", "tiny")]
    report = {}
    write_attachment(obj, keys, points, np.stack([points * 1e-3, points * 1e-6]), report)
    assert list(wrote) == ["Basis", "blink"]
    assert report == {"omitted_keys": ["tiny"], "omission_threshold_m": 1e-5, "written_keys": 1}
    assert np.allclose(wrote["blink"].data.xyz, points * 1.001)
