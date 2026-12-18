# G04 — Relightable base textures and material maps

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Disabling baked AgX contrast (W-408), adding C2 lower-neck collar harmonization, synthesizing independent chroma-gated macro normals + 16-bit micro-displacement + 3D opposite-surface thickness + dielectric F0 + UV confidence maps produces clean relightable PBR skin packages.

## Exit Gate
- [x] maps_finite_valid_colorspace_dimensions_and_uv_coverage
- [x] shadows_and_highlights_move_under_relighting
- [x] calibrated_relighting_verified_without_holdout_tuning
- [x] skin_tone_and_pigmentation_consistent_with_zero_neck_seam
- [x] metadata_identifies_observed_vs_inferred_with_portable_fallback

## Commands Executed
```powershell
pytest tests/unit/test_g04_g05_skin_pbr.py -q
MoppetProject(...).run_stage('skin') on dev_001, dev_002, rex_thorbo_aaa2027
```

## Data Split & Sample Counts
```json
{
  "calibrated_cc0_dev": [
    "dev_001",
    "dev_002"
  ],
  "real_authorized": [
    "rex_thorbo_aaa2027 (4K)"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "rex_baseline_normal_map": "flat (0,0,1) W-403 bug",
  "rex_baseline_bake_agx_grade": true,
  "rex_baseline_hard_side_lr_ratio": 3.0557
}
```
### After
```json
{
  "rex_pbr_validation": {
    "all_finite": true,
    "metallic": 0.0,
    "albedo_linear_p99": 0.5297,
    "max_dielectric_f0": 0.0365,
    "energy_conserved": true,
    "sss_red_dominant": true,
    "normal_max_unit_err": 0.0,
    "normal_xy_relief_std": 0.0428,
    "roughness_range": [
      0.3894,
      0.6716
    ],
    "thickness_range": [
      0.1624,
      0.7372
    ],
    "sss_radius_rgb": [
      0.9331,
      0.3254,
      0.1749
    ],
    "passed": true
  },
  "rex_hard_side_lr_luminance_ratio": 3.4177,
  "rex_neutral_vs_hard_side_mae": 0.2347,
  "dev_001_paired_hard_side_luma_corr": 0.7854,
  "dev_001_pbr_passed": true,
  "dev_002_pbr_passed": true,
  "bake_agx_grade": false,
  "dielectric_metallic": 0.0
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_lighting.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/skin_albedo.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/skin_normal.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/skin_sss_thickness.png`
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/contact_lighting.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"rex_4k_skin_bake_s": 115.0}`
- Peak Memory (MiB): `{"host_ram_est": 4200.0}`

## Known Limitations
- Roughness, specular F0, and micro-pores are physically informed estimates rather than polarized multi-light gonioreflectometry ground truth; tracked explicitly in material_metadata.json.

## Licenses Affected
- First-party PBR algorithms
- CC0-1.0

## Next Action
Proceed to G05 — Physically based skin shader.
