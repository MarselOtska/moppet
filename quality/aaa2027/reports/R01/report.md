# R01 — Anatomical geometry, bilateral refit, and canonical MikkTSpace topology (G02, G03)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Gating silhouette loss strictly to calibrated cameras (excluding uncalibrated canonical_portrait profiles) + natural resting eyelid hooding + MikkTSpace tangents eliminates profile nose/lip squish (-8.4..+13.5 mm -> -3.32..+4.59 mm) and yields deformation-ready topology.

## Measured Metrics
```json
{
  "rex_head_delta_y_mm": [
    -3.32,
    4.59
  ],
  "rex_integrity": {
    "vertex_count": 105129,
    "triangle_count": 210176,
    "non_finite_vertices": 0,
    "degenerate_faces": 0,
    "flipped_faces_vs_rest": 0,
    "non_manifold_edges": 0,
    "open_boundary_edges": 80,
    "connected_components": 1,
    "largest_component_verts": 105129,
    "head_width_m": 0.1949,
    "head_depth_m": 0.2283,
    "proportions_plausible": true,
    "passed": true
  },
  "rex_uv": {
    "triangle_count": 210176,
    "uv_flipped_triangles": 0,
    "uv_zero_area_triangles": 0,
    "uv_outside_unit_square": 0,
    "total_uv_area_fraction": 0.7784,
    "head_uv_area_pct": 49.42,
    "border_padding_px_at_4k": 33.01,
    "heavy_overlap_bins_1k": 5896,
    "passed": true
  },
  "rex_roundtrip": {
    "mesh_primitives": 13,
    "has_normals": true,
    "has_uvs": true,
    "max_normal_unit_err": 0.0,
    "body_roundtrip_max_drift_mm": 0.0,
    "passed": true
  },
  "unseen_cohort_surface_error_mm": {
    "mean_of_medians": 0.584,
    "worst_median": 0.631,
    "mean_of_p95s": 2.423,
    "worst_p95": 3.01
  },
  "head_neck_lod0_tris": 46496
}
```

## Visual & Machine Evidence
- `quality/aaa2027/reference-sheets/rexthrobo/refsheet_manifest.json`
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r00_aovs.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/contact_webgpu_angles_lights.png`

**Next Action**: Proceed to R02.
