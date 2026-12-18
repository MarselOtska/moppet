"""Scene.world_matrices rotation keys: a node index, or a node name that names exactly one node.

Codex A03 review 20261214T024916Z: with a skinned `head` joint and an unskinned duplicate node also
called `head`, the name lookup kept the last node with the name and silently posed the duplicate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from moppet.aaa2027.v4.glb_scene import Scene

Q90Z = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])  # 90 degrees about +Z, glTF xyzw


def _scene() -> Scene:
    """root(0) -> neck(1) -> head joint(2) -> eye(3); root(0) -> unskinned duplicate `head`(4) -> tip(5)."""
    nodes = [
        {"name": "root", "children": [1, 4]},
        {"name": "neck", "translation": [0.0, 1.0, 0.0], "children": [2]},
        {"name": "head", "translation": [0.0, 0.2, 0.0], "children": [3]},
        {"name": "eye", "translation": [0.1, 0.1, 0.0]},
        {"name": "head", "translation": [0.0, 1.2, 0.5], "mesh": 0, "children": [5]},
        {"name": "tip", "translation": [0.1, 0.1, 0.0]},
    ]
    parents = {1: 0, 2: 1, 3: 2, 4: 0, 5: 4}
    return Scene(path=Path("synthetic.glb"), gltf={"nodes": nodes, "skins": [{"joints": [0, 1, 2, 3]}]}, prims=[],
                 parents=parents)


def _pos(w: list[np.ndarray], i: int) -> np.ndarray:
    return w[i][:3, 3]


def test_an_ambiguous_name_is_refused_instead_of_posing_the_last_node():
    sc = _scene()
    with pytest.raises(ValueError, match=r"'head' is ambiguous: nodes \[2, 4\]"):
        sc.world_matrices({"head": Q90Z})


def test_a_node_index_poses_exactly_that_node():
    sc = _scene()
    rest = sc.world_matrices()
    w = sc.world_matrices({2: Q90Z})
    # the joint's child swings: eye offset (0.1, 0.1) turns 90 degrees about +Z to (-0.1, 0.1)
    np.testing.assert_allclose(_pos(w, 3) - _pos(w, 2), [-0.1, 0.1, 0.0], atol=1e-12)
    # the duplicate and its child stay at rest
    np.testing.assert_array_equal(w[4], rest[4])
    np.testing.assert_array_equal(w[5], rest[5])
    np.testing.assert_array_equal(w[2][:3, 3], rest[2][:3, 3])


def test_numpy_integer_index_is_accepted():
    sc = _scene()
    np.testing.assert_array_equal(sc.world_matrices({np.int64(2): Q90Z})[3], sc.world_matrices({2: Q90Z})[3])


def test_a_unique_name_still_works_and_equals_its_index():
    sc = _scene()
    by_name, by_idx = sc.world_matrices({"neck": Q90Z}), sc.world_matrices({1: Q90Z})
    for a, b in zip(by_name, by_idx, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(by_name[3], sc.world_matrices()[3])


def test_a_name_no_node_has_is_skipped_as_before():
    sc = _scene()
    for a, b in zip(sc.world_matrices({"jaw": Q90Z}), sc.world_matrices(), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("key", [6, -1])
def test_an_index_out_of_range_is_refused(key):
    with pytest.raises(ValueError, match="out of range"):
        _scene().world_matrices({key: Q90Z})


def test_the_same_node_by_name_and_by_index_is_refused():
    with pytest.raises(ValueError, match="more than one rotation"):
        _scene().world_matrices({"neck": Q90Z, 1: Q90Z})


@pytest.mark.parametrize("key", [True, 2.0, None, ("head", 0)])
def test_other_key_types_are_refused(key):
    with pytest.raises(TypeError, match="expected a node index"):
        _scene().world_matrices({key: Q90Z})


def test_posed_skins_through_the_index_key():
    """posed() hands the keys to world_matrices: an unskinned prim on the duplicate node does not move
    when the joint is posed by index."""
    from moppet.aaa2027.v4.glb_scene import Prim

    sc = _scene()
    prim = Prim(mesh_name="dup", node_index=4, material=None, positions=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
                faces=np.zeros((0, 3), dtype=np.int64))
    np.testing.assert_array_equal(sc.posed(prim, joint_rot={2: Q90Z}, zup=False), sc.posed(prim, zup=False))
    with pytest.raises(ValueError, match="ambiguous"):
        sc.posed(prim, joint_rot={"head": Q90Z}, zup=False)
