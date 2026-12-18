# G03 — Production topology, UVs and baking

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Deterministic quad-to-triangle splitting (0,1,2)+(0,2,3) in _export_head_npz combined with Catmull-Clark L1 morph-preserving subdivision, bow-tie UV winding repair, and 2048px triangle-rasterized UV masks delivers stable cross-identity topology, 0 flipped UV triangles, and 0.0 mm GLB roundtrip precision.

## Exit Gate
- [x] canonical_vertex_and_region_correspondence_stable
- [x] zero_unintended_uv_flipped_zero_area_or_oob
- [x] texel_density_and_mip_padding_satisfy_profile
- [x] baked_geometry_preserves_silhouette_without_seams
- [x] export_import_roundtrip_preserves_normals_uvs_scale

## Commands Executed
```powershell
pytest tests/unit/test_g02_g03_geometry.py -q
validate_canonical_correspondence(dev_001, dev_002) & validate_uv_layout & validate_glb_roundtrip on rex_thorbo_aaa2027
```

## Data Split & Sample Counts
```json
{
  "cross_identity_pair": [
    "dev_001 (female)",
    "dev_002 (male)"
  ],
  "hero_asset": "rex_thorbo_aaa2027"
}
```

## Metrics (Before vs After)
### Before
```json
{
  "pre_fix_subdiv_flipped_uv_triangles": 246,
  "pre_fix_same_face_topology_across_identities": false
}
```
### After
```json
{
  "canonical_vertex_count": 105129,
  "head_neck_lod0_triangles": 43381,
  "same_face_topology": true,
  "uv_correspondence_max_diff": 0.0,
  "same_morph_names": true,
  "rex_uv_flipped_triangles": 0,
  "rex_uv_zero_area_triangles": 0,
  "rex_uv_outside_unit_square": 0,
  "rex_head_uv_area_pct": 50.14,
  "rex_border_padding_px_at_4k": 33.01,
  "rex_glb_roundtrip_max_drift_mm": 0.0,
  "rex_glb_max_normal_unit_err": 0.0
}
```

## Visual Evidence
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/contact_passes.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_passes.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_angles.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"base_hd_build_s": 28.0}`
- Peak Memory (MiB): `{"blender_ram_est": 2200.0}`

## Known Limitations
- Shared 4-tile UDIM packing into single 4K runtime atlas trades some torso texel density for 45% head texel focus and single-draw-call runtime simplicity.

## Licenses Affected
- CC0-1.0 (Vitruvian topology)
- First-party code

## Next Action
Proceed to G04 — Relightable base textures and physically based material maps.
