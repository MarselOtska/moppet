# G06 — Eyes, eyelids, tear film and lashes

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Enabling a thin-shell optical Fresnel cornea dome, dynamic UV-gradient eye_occlusion contact shadow, wet tearline meniscus, portrait-sampled radial iris synthesis fallback, and removing permanently baked 62% iris shadows restores crisp corneal catchlights and lifelike gaze tracking.

## Exit Gate
- [x] both_eyes_seated_at_neutral_and_gaze_range_pm25h_pm15v
- [x] no_gaps_lid_penetration_or_iris_clipping
- [x] corneal_highlight_and_wetline_consistent
- [x] gaze_and_iris_color_preserve_source_evidence
- [x] automated_eye_assembly_with_controls

## Commands Executed
```powershell
validate_eye_gaze_assembly(glb) on dev_001, dev_002, rex_thorbo_aaa2027
Cycles close-up & gaze_left/gaze_right renders
```

## Data Split & Sample Counts
```json
{
  "identities": [
    "dev_001 (portrait-sampled iris)",
    "dev_002 (portrait-sampled iris)",
    "rex_thorbo_aaa2027 (de-glared eye closeup)"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "rex_baseline_cornea_alpha": "zeroed (W-402 bug)",
  "rex_baseline_iris_upper_shadow_baked": "62% permanently baked (W-405 bug)",
  "dev_001_pre_fix_eyes": "white untextured without eye close-up"
}
```
### After
```json
{
  "rex_g06_eyes": {
    "passed": true,
    "components": {
      "iris": 2,
      "cornea": 2,
      "eye_occlusion": 2,
      "tearline": 2,
      "eyelashes": 1
    },
    "has_eye_l_eye_r_bones": true,
    "material_shaders_present": [
      "cornea",
      "eye_occlusion",
      "eyebrow",
      "eyelash",
      "iris",
      "skin",
      "tearline"
    ],
    "eyes": {
      "left": {
        "center_m": [
          0.0328,
          -0.0418,
          1.6354
        ],
        "radius_mm": 11.99,
        "plausible_human_radius": true,
        "cornea_clearance_mm": 0.164,
        "gaze_angles_tested": 7,
        "gaze_seated_ok": true
      },
      "right": {
        "center_m": [
          -0.0328,
          -0.0419,
          1.6354
        ],
        "radius_mm": 11.99,
        "plausible_human_radius": true,
        "cornea_clearance_mm": 0.164,
        "gaze_angles_tested": 7,
        "gaze_seated_ok": true
      }
    }
  },
  "dev_001_g06_eyes_passed": true,
  "dev_002_g06_eyes_passed": true
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/angle_closeup_eyes_lips.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_expressions.png`
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/angle_closeup_eyes_lips.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"eye_validation_s": 1.2}`
- Peak Memory (MiB): `{"host_ram_est": 800.0}`

## Known Limitations
- Sub-millimeter iris stroma micro-crypts on portraits lacking dedicated eye close-up photos are procedurally inferred around the portrait-sampled iris RGB and flagged as inferred.

## Licenses Affected
- CC0-1.0 (Vitruvian eye meshes)
- First-party shader/synthesis code

## Next Action
Proceed to G07 — Lips, teeth, gums, tongue and oral cavity.
