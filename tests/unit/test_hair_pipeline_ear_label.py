"""The ear set is a label of the base mesh topology. A scalp that carries its own, smaller ear mask must not
grow hair on vertices the topology calls ear."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hair.canonical_scalp import CanonicalScalpMap, sample_canonical_follicles
from moppet.hair.pipeline_v3 import apply_ear_label


def _scalp(own_ear: np.ndarray, *, flagged_without_a_face: tuple[int, ...] = ()) -> tuple[CanonicalScalpMap, np.ndarray]:
    """A strip of 6 triangles over full-mesh vertices 2..9 of a 12-vertex mesh; vertices 0, 1, 10, 11 are not scalp.

    ``flagged_without_a_face`` adds mesh vertices that are flagged scalp and listed among the scalp's
    vertices although no scalp face uses them (one of the two numberings found in stored scalp files).
    """
    full = np.zeros((12, 3), np.float32)
    full[:, 0] = np.arange(12) // 2 * 0.01
    full[:, 1] = np.arange(12) % 2 * 0.01
    faces_full = np.array([[2, 3, 4], [3, 5, 4], [4, 5, 6], [5, 7, 6], [6, 7, 8], [7, 9, 8], [0, 1, 2], [9, 10, 11]], np.int32)
    face_is_scalp = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)
    used = np.unique(np.concatenate([faces_full[face_is_scalp].ravel(), np.asarray(flagged_without_a_face, np.int32)]))   # 2..9, plus the extras
    remap = -np.ones(12, np.int64)
    remap[used] = np.arange(len(used))
    vert_is_scalp = np.zeros(12, bool)
    vert_is_scalp[used] = True
    n = len(used)
    scalp = CanonicalScalpMap(
        head_center=np.zeros(3, np.float32), scalp_verts_world=full[used], scalp_normals_world=np.tile(np.array([[0, 0, 1.0]], np.float32), (n, 1)),
        scalp_uv=full[used][:, :2] * 10.0, scalp_prob=np.ones(n, np.float32), scalp_faces=remap[faces_full[face_is_scalp]].astype(np.int32),
        scalp_tri_weights=np.full(6, 1 / 6, np.float32), full_vert_is_scalp=vert_is_scalp, full_face_is_scalp=face_is_scalp,
        uv_occupancy_grid=np.ones((4, 4), np.float32), uv_resolution=4, scalp_surface_area_cm2=3.0, hairline_z_front=0.0,
        ear_pinna_mask=own_ear, hairline_feather=np.ones(n, np.float32), gender="female",
    )
    return scalp, faces_full


def test_faces_touching_a_topology_ear_vertex_get_no_roots_and_the_ear_mask_becomes_the_union() -> None:
    own = np.zeros(12, bool)
    own[11] = True                                                    # the file's own, too small ear mask
    scalp, faces_full = _scalp(own)
    label = np.zeros(12, bool)
    label[[8, 9, 10]] = True                                          # the topology says 8, 9 and 10 are ear

    fixed, info = apply_ear_label(scalp, faces_full, label)

    assert fixed.ear_pinna_mask.tolist() == (own | label).tolist()
    assert fixed.scalp_tri_weights[4:].tolist() == [0.0, 0.0]         # the two faces that touch vertex 8 or 9
    assert fixed.scalp_tri_weights[:4].tolist() == pytest.approx([0.25] * 4)
    assert info == {"ear_vertices_in_scalp_file": 1, "ear_vertices_in_label": 3, "scalp_vertices_on_ear": 2, "scalp_faces_on_ear": 2, "root_weight_removed": pytest.approx(1 / 3)}
    roots, _, _ = sample_canonical_follicles(fixed, 4000, seed=1)
    assert float(roots[:, 0].max()) <= 0.03 + 1e-6                    # nothing beyond vertices 6 and 7 (x = 0.03)
    assert scalp.scalp_tri_weights.tolist() == pytest.approx([1 / 6] * 6)   # the input is not modified


def test_a_scalp_that_already_respects_the_label_is_returned_unchanged() -> None:
    scalp, faces_full = _scalp(np.zeros(12, bool))
    label = np.zeros(12, bool)
    label[[0, 11]] = True

    fixed, info = apply_ear_label(scalp, faces_full, label)

    assert fixed.scalp_tri_weights.tolist() == scalp.scalp_tri_weights.tolist()
    assert info["scalp_faces_on_ear"] == 0 and info["root_weight_removed"] == 0.0


def test_a_label_for_another_topology_is_refused() -> None:
    scalp, faces_full = _scalp(np.zeros(12, bool))

    with pytest.raises(ValueError, match="topology"):
        apply_ear_label(scalp, faces_full, np.zeros(13, bool))


def test_a_scalp_that_lists_a_flagged_vertex_no_face_uses_is_numbered_by_its_flags() -> None:
    scalp, faces_full = _scalp(np.zeros(12, bool), flagged_without_a_face=(0,))   # scalp vertex 0 is mesh vertex 0; mesh vertex 2 is scalp vertex 1
    label = np.zeros(12, bool)
    label[[8, 9, 10]] = True

    fixed, info = apply_ear_label(scalp, faces_full, label)

    assert fixed.scalp_tri_weights[4:].tolist() == [0.0, 0.0]
    assert fixed.scalp_tri_weights[:4].tolist() == pytest.approx([0.25] * 4)
    assert info["scalp_vertices_on_ear"] == 2 and info["scalp_faces_on_ear"] == 2


def test_a_scalp_whose_faces_are_not_its_meshs_scalp_faces_is_refused() -> None:
    scalp, faces_full = _scalp(np.zeros(12, bool))
    other_mesh = faces_full.copy()
    other_mesh[:6] = other_mesh[:6][:, [0, 1, 2]] + np.array([[0, 0, 0]] * 5 + [[0, 0, -1]], np.int32)   # last scalp face 7, 9, 7: same vertex set, another face

    with pytest.raises(ValueError, match="scalp faces"):
        apply_ear_label(scalp, other_mesh, np.zeros(12, bool))
