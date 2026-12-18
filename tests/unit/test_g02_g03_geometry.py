"""Unit and integration tests for G02 (anatomy master geometry) & G03 (canonical topology, UVs, GLB round-trip)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.geometry.anatomy_master import (
    check_mesh_integrity_arrays,
    compute_vertex_confidence_and_regions,
    evaluate_surface_accuracy_mm,
    refine_anatomical_secondary_forms,
)
from moppet.geometry.uv_bake import validate_uv_layout


def _make_sphere_head(radius: float = 0.09, n_lat: int = 24, n_lon: int = 32) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([
                radius * np.sin(theta) * np.cos(phi),
                radius * np.sin(theta) * np.sin(phi),
                1.62 + radius * 1.15 * np.cos(theta),
            ])
    verts = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            if i > 0:
                faces.append([a, c, b])
            if i < n_lat - 1:
                faces.append([b, c, d])
    return verts, np.asarray(faces, dtype=np.int32)


def test_g02_surface_accuracy_evaluator_exact_and_shifted() -> None:
    v, _ = _make_sphere_head()
    # Rigid translation + tiny 0.4 mm noise -> rigid ICP recovers <= 1.0 mm error
    rng = np.random.default_rng(7)
    v_pred = v + np.array([0.03, -0.02, 0.05], dtype=np.float32) + rng.normal(0.0, 0.0004, size=v.shape).astype(np.float32)
    rep = evaluate_surface_accuracy_mm(v_pred, v)
    assert rep["median_mm"] < 1.0
    assert rep["p95_mm"] < 2.5
    assert rep["passed_g02_gate"] is True


def test_g02_mesh_integrity_confidence_and_secondary_anatomy() -> None:
    v, f = _make_sphere_head()
    integ = check_mesh_integrity_arrays(v, f)
    assert integ["non_finite_vertices"] == 0
    assert integ["degenerate_faces"] == 0
    assert integ["non_manifold_edges"] == 0
    assert integ["connected_components"] == 1
    assert integ["proportions_plausible"] is True
    assert integ["passed"] is True

    socks = {
        "left": {"center": [0.032, -0.072, 1.64], "radius": 0.012},
        "right": {"center": [-0.032, -0.072, 1.64], "radius": 0.012},
    }
    conf, labels, legend = compute_vertex_confidence_and_regions(v, f, socks, ["front", "three_quarter_left"])
    assert conf.shape == (len(v),)
    assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0
    assert labels.shape == (len(v),)
    assert "neck_scm" in legend

    v_ref = refine_anatomical_secondary_forms(v, f, socks, strength=1.0)
    max_move_mm = float(np.max(np.linalg.norm(v_ref - v, axis=1)) * 1000.0)
    assert max_move_mm <= 1.25


def test_g03_uv_layout_validator_catches_flips_and_passes_clean() -> None:
    # Clean non-overlapping grid UVs padded inside [0.02, 0.98]
    tris = []
    for i in range(4):
        for j in range(4):
            u0, u1 = 0.02 + i * 0.22, 0.02 + (i + 1) * 0.22
            v0, v1 = 0.02 + j * 0.22, 0.02 + (j + 1) * 0.22
            tris.append([[u0, v0], [u1, v0], [u1, v1]])
            tris.append([[u0, v0], [u1, v1], [u0, v1]])
    tri_uvs = np.asarray(tris, dtype=np.float32)
    rep = validate_uv_layout(tri_uvs, tex_size=4096)
    assert rep["uv_flipped_triangles"] == 0
    assert rep["uv_outside_unit_square"] == 0
    assert rep["passed"] is True

    # Flip one triangle -> validator must catch it
    bad = tri_uvs.copy()
    bad[0] = bad[0, [0, 2, 1]]
    rep_bad = validate_uv_layout(bad, tex_size=4096)
    assert rep_bad["uv_flipped_triangles"] == 1
    assert rep_bad["passed"] is False
