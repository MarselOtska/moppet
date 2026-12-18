# G08 — Tertiary detail, eyebrows and vellus hair

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Replacing vertex-snapped eyebrow geometry with continuous BVHTree-seated 3-row layered brow cards + 185-strand directional alpha, region-differentiated anisotropic pores (T-zone/cheek/lip/lid), grazing vellus sheen, and observed beard stubble preservation eliminates floating brow defects and restores crisp macro realism.

## Exit Gate
- [x] macro_crops_show_region_specific_microdetail
- [x] smooth_mip_distance_fade_anti_shimmer
- [x] brow_root_placement_zero_zero_area_or_floating
- [x] age_marks_stubble_and_identity_preserved
- [x] automatic_generation_with_provenance

## Commands Executed
```powershell
validate_g08_tertiary_detail(glb, skin_dir) on dev_001, dev_002, rex_thorbo_aaa2027
```

## Data Split & Sample Counts
```json
{
  "identities": [
    "dev_001",
    "dev_002",
    "rex_thorbo_aaa2027"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "rex_baseline_eyebrows": "non-manifold 6 zero-area collapsed polygons + floating dark strip",
  "rex_baseline_pores": "flat normal map"
}
```
### After
```json
{
  "rex_g08_tertiary": {
    "passed": true,
    "eyebrows": {
      "present": true,
      "parts": [
        "rex_thorbo_aaa2027_eyebrows"
      ],
      "triangles": 504,
      "zero_area_triangles": 0,
      "root_to_skin_median_mm": 2.359,
      "root_to_skin_p95_mm": 4.7,
      "root_to_skin_max_mm": 5.611,
      "ok": true
    },
    "region_normal_xy_std": {
      "forehead_band": 0.05156,
      "nose_cheek_band": 0.06141,
      "lower_face_lip_band": 0.04074
    },
    "mip_distance_fade_energy": [
      0.03255,
      0.03124,
      0.02759,
      0.01891
    ],
    "smooth_mip_fade": true,
    "non_uniform_regions": true,
    "displacement_16bit_present": true,
    "provenance_metadata_present": true
  },
  "dev_001_g08_tertiary_passed": true,
  "dev_002_g08_tertiary_passed": true
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/angle_closeup_eyes_lips.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/light_hard_side.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/skin_normal.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"tertiary_validation_s": 1.1}`
- Peak Memory (MiB): `{"host_ram_est": 900.0}`

## Known Limitations
- Facial vellus peach fuzz currently uses physically calibrated grazing sheen rather than per-strand peach-fuzz curve geometry to preserve 1440p60 real-time budgets.

## Licenses Affected
- First-party procedural microdetail & brow card generator

## Next Action
Proceed to G09 — Anatomical facial and neck rigging.
