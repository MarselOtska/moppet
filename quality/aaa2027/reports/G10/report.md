# G10 — Dynamic wrinkle and material deformation

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Baking UV-remapped 3-region anatomical dynamic wrinkle masks and normal atlases into 03_skin + GLB moppet extensions, driven monotonically by ARKit action units with RNM normal blending and zero neutral drift, adds deformation-aware skin detail without popping or resting artifacts.

## Exit Gate
- [x] neutral_matches_static_baseline_within_tolerance
- [x] brow_frown_squint_smile_and_asymmetric_activate_regions
- [x] wrinkles_emerge_smoothly_monotonically
- [x] embedded_maps_and_runtime_sidecar_present
- [x] lightweight_lower_lod_fallback_configured

## Commands Executed
```powershell
validate_dynamic_wrinkle_system(03_skin) on dev_001, dev_002, rex_thorbo_aaa2027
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
  "baseline_dynamic_wrinkles": "missing wrinkle_mask.png and wrinkle_normal.png in 03_skin"
}
```
### After
```json
{
  "rex_g10_wrinkles": {
    "passed": true,
    "neutral_drift": {
      "normal_max": 0.0,
      "roughness_max": 0.0,
      "albedo_max": 0.0
    },
    "expressions": {
      "frown": {
        "weights_3": [
          0.99,
          0.0,
          0.0
        ],
        "active_normal_xy_delta": 0.1719,
        "min_nz": 0.7752,
        "unit_err": 0.0,
        "ok": true
      },
      "brow_raise": {
        "weights_3": [
          0.0,
          1.0,
          0.0
        ],
        "active_normal_xy_delta": 0.2486,
        "min_nz": 0.7667,
        "unit_err": 0.0,
        "ok": true
      },
      "smile": {
        "weights_3": [
          0.0,
          0.0,
          0.999
        ],
        "active_normal_xy_delta": 0.1254,
        "min_nz": 0.8276,
        "unit_err": 0.0,
        "ok": true
      },
      "asymmetric_brow": {
        "weights_3": [
          0.0,
          0.807,
          0.0
        ],
        "active_normal_xy_delta": 0.2026,
        "min_nz": 0.8428,
        "unit_err": 0.0,
        "ok": true
      }
    },
    "emergence_ramp": [
      0.0,
      0.00591,
      0.01024,
      0.01292,
      0.01402
    ],
    "monotonic_smooth": true,
    "embedded_maps_present": true
  },
  "dev_001_g10_passed": true
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/wrinkle_mask.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/03_skin/wrinkle_normal.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_expressions.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"wrinkle_validation_s": 0.4}`
- Peak Memory (MiB): `{"host_ram_est": 500.0}`

## Known Limitations
- Runtime WebGPU dynamic wrinkle normals are bound on LOD0-LOD1 hero meshes and intentionally fall back to static primary normals on distant LOD2-LOD4 meshes to protect sampler and ALU budgets.

## Licenses Affected
- First-party dynamic wrinkle synthesis & TSL shader

## Next Action
Proceed to G11 — Renderer integration and physically consistent lighting.
