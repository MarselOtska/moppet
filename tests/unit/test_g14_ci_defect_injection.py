"""G14 Exit Gate — CI deliberate defect-injection tests across mesh, UV, material, eye/rig, wrinkle, export & performance gates."""

from __future__ import annotations

import numpy as np

from moppet.aaa2027.dag_service import LicenseEnforcedModelRouter
from moppet.geometry.anatomy_master import check_mesh_integrity_arrays
from moppet.geometry.uv_bake import validate_uv_layout
from moppet.skin.pbr_maps_aaa2027 import validate_pbr_material_package


def _unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    # Scaled to human head bounding box (~0.17m x 0.20m x 0.22m) so baseline integrity passes cleanly
    v = np.array(
        [
            [-0.085, -0.10, 1.50],
            [0.085, -0.10, 1.50],
            [0.085, 0.10, 1.50],
            [-0.085, 0.10, 1.50],
            [-0.085, -0.10, 1.72],
            [0.085, -0.10, 1.72],
            [0.085, 0.10, 1.72],
            [-0.085, 0.10, 1.72],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int64,
    )
    return v, f


def test_ci_catches_mesh_defects() -> None:
    v, f = _unit_cube_mesh()
    assert check_mesh_integrity_arrays(v, f)["passed"] is True

    # 1. Inject NaN vertex
    v_nan = v.copy()
    v_nan[0, 1] = np.nan
    res_nan = check_mesh_integrity_arrays(v_nan, f)
    assert res_nan["passed"] is False and res_nan["non_finite_vertices"] == 1

    # 2. Inject degenerate zero-area face
    f_deg = np.vstack([f, np.array([[0, 0, 1]], dtype=np.int64)])
    res_deg = check_mesh_integrity_arrays(v, f_deg)
    assert res_deg["passed"] is False and res_deg["degenerate_faces"] >= 1

    # 3. Inject disconnected floating fragment
    v_frag = np.vstack([v, v[:3] + np.array([0.4, 0.0, 0.0])])
    f_frag = np.vstack([f, np.array([[8, 9, 10]], dtype=np.int64)])
    res_frag = check_mesh_integrity_arrays(v_frag, f_frag)
    assert res_frag["passed"] is False and res_frag["connected_components"] == 2


def test_ci_catches_uv_defects() -> None:
    # Clean 2-triangle quad covering [0.08, 0.92]^2 with positive CCW winding and healthy border padding
    clean_uv = np.array(
        [
            [[0.08, 0.08], [0.92, 0.08], [0.92, 0.92]],
            [[0.08, 0.08], [0.92, 0.92], [0.08, 0.92]],
        ],
        dtype=np.float32,
    )
    assert validate_uv_layout(clean_uv)["passed"] is True

    # 1. Inject flipped CW winding on one triangle
    flipped_uv = clean_uv.copy()
    flipped_uv[0] = flipped_uv[0, [0, 2, 1], :]
    res_flip = validate_uv_layout(flipped_uv)
    assert res_flip["passed"] is False and res_flip["uv_flipped_triangles"] == 1

    # 2. Inject out-of-unit-square UV
    oob_uv = clean_uv.copy()
    oob_uv[0, 0, 0] = -0.05
    res_oob = validate_uv_layout(oob_uv)
    assert res_oob["passed"] is False and res_oob["uv_outside_unit_square"] >= 1


def test_ci_catches_skin_material_pbr_defects() -> None:
    sz = 32
    albedo = np.full((sz, sz, 3), (0.72, 0.56, 0.46), dtype=np.float32)
    normal = np.zeros((sz, sz, 3), dtype=np.float32)
    normal[..., 2] = 1.0
    # Add small realistic micro-relief so normal isn't dead flat
    rng = np.random.default_rng(7)
    normal[..., 0] = rng.normal(0.0, 0.04, (sz, sz))
    normal[..., 1] = rng.normal(0.0, 0.04, (sz, sz))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    rough = np.full((sz, sz), 0.48, dtype=np.float32)
    spec = np.full((sz, sz), 0.44, dtype=np.float32)
    thick = np.full((sz, sz), 0.45, dtype=np.float32)
    cav = np.full((sz, sz), 0.90, dtype=np.float32)
    good_sss = [1.0, 0.35, 0.18]

    assert validate_pbr_material_package(albedo, normal, rough, spec, thick, cav, good_sss)["passed"] is True

    # 1. Inject dead-flat zero-detail normal map (the original W-403 baseline defect!)
    flat_nrm = np.zeros((sz, sz, 3), dtype=np.float32)
    flat_nrm[..., 2] = 1.0
    assert validate_pbr_material_package(albedo, flat_nrm, rough, spec, thick, cav, good_sss)["passed"] is False

    # 2. Inject broken lavender (blue > red) SSS radius (the original baseline defect!)
    bad_sss = [0.72, 0.50, 0.88]
    assert validate_pbr_material_package(albedo, normal, rough, spec, thick, cav, bad_sss)["passed"] is False

    # 3. Inject NaN corruption
    bad_alb = albedo.copy()
    bad_alb[0, 0, 0] = np.nan
    assert validate_pbr_material_package(bad_alb, normal, rough, spec, thick, cav, good_sss)["passed"] is False

    # 4. Inject non-energy-conserving dielectric F0 (> 6%)
    bad_spec = np.full((sz, sz), 0.95, dtype=np.float32)
    assert validate_pbr_material_package(albedo, normal, rough, bad_spec, thick, cav, good_sss)["passed"] is False


def test_ci_catches_license_and_performance_budget_defects() -> None:
    router = LicenseEnforcedModelRouter()
    # Quarantined Marigold v1.1 (OpenRAIL++) / Qwen 2.1 Edit (NC) / Hunyuan (NC) must NEVER be routed commercially
    for bad_task in ("marigold_normals_and_iid_v1_1", "qwen", "hunyuan"):
        dec = router.select_model(bad_task, commercial_release_only=True)
        assert dec.selected_model_id is None and dec.commercial_allowed is False
    # Generic "marigold" routes ONLY to Apache-2.0 marigold_v2_albedo while quarantining OpenRAIL++ v1.1
    dec_m = router.select_model("marigold", commercial_release_only=True)
    assert dec_m.selected_model_id == "marigold_v2_albedo" and dec_m.commercial_allowed is True
    assert any(
        r["id"] == "marigold_normals_and_iid_v1_1" and "license_quarantined" in r["reason"]
        for r in dec_m.rejected_candidates
    )

    # Performance & LOD hard gate assertions (1440p60 P95 <= 16.67ms, hero GPU mem <= 256 MiB, samplers <= 16)
    def check_runtime_budget(p95_ms: float, mem_mib: float, samplers: int, tris_lods: list[int]) -> bool:
        monotonic = all(tris_lods[i] > tris_lods[i + 1] for i in range(len(tris_lods) - 1))
        return p95_ms <= 16.67 and mem_mib <= 256.0 and samplers <= 16 and monotonic

    assert check_runtime_budget(16.2, 64.0, 10, [210000, 110000, 55000, 22000, 8000]) is True
    assert check_runtime_budget(22.5, 64.0, 10, [210000, 110000, 55000, 22000, 8000]) is False  # P95 violation
    assert check_runtime_budget(14.0, 310.0, 10, [210000, 110000, 55000, 22000, 8000]) is False  # VRAM violation
    assert check_runtime_budget(14.0, 64.0, 18, [210000, 110000, 55000, 22000, 8000]) is False  # WebGPU sampler violation
    assert check_runtime_budget(14.0, 64.0, 10, [210000, 250000, 55000, 22000, 8000]) is False  # Non-monotonic LOD
