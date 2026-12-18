# G09 — Facial and neck rig / deformation

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Transferring the canonical 67-morph (52 ARKit + 15 Viseme) rig through Catmull-Clark L1 correspondence with full head/neck_01/neck_02/jaw/eye_l/eye_r/tongue skeletal weights achieves 0.0 mm blink closure gap and clean multi-action expression combinations automatically across identities.

## Exit Gate
- [x] canonical_rig_autofits_identities_without_manual_weighting
- [x] required_controls_and_test_clips_run
- [x] blink_closure_residual_gap_le_0_5mm
- [x] no_unintended_interpenetration_collapse_or_combo_explosion
- [x] export_import_preserves_controls_weights_morphs

## Commands Executed
```powershell
validate_facial_neck_rig(glb) & 10-expression Cycles OptiX sheet on rex_thorbo_aaa2027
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
  "baseline_bones": "missing neck_02 and tongue bones; jaw rigid"
}
```
### After
```json
{
  "rex_g09_rig": {
    "passed": true,
    "arkit_52_present": 52,
    "arkit_missing": [],
    "arkit_degenerate": [],
    "total_morphs": 67,
    "required_bones": {
      "head": true,
      "neck_01": true,
      "neck_02": true,
      "jaw": true,
      "eye_l": true,
      "eye_r": true,
      "tongue": true
    },
    "blink_closure_residual_gap_mm": {
      "left": 0.0,
      "right": 0.0
    },
    "max_blink_gap_mm": 0.0,
    "combo_max_displacement_mm": {
      "smile_squint": 10.17,
      "frown_jaw": 24.11,
      "asymmetric": 10.17,
      "speech_aa_oo": 28.47
    },
    "combos_stable": true
  },
  "dev_001_g09_rig": {
    "passed": true,
    "arkit_52_present": 52,
    "arkit_missing": [],
    "arkit_degenerate": [],
    "total_morphs": 67,
    "required_bones": {
      "head": true,
      "neck_01": true,
      "neck_02": true,
      "jaw": true,
      "eye_l": true,
      "eye_r": true,
      "tongue": true
    },
    "blink_closure_residual_gap_mm": {
      "left": 0.0,
      "right": 0.0
    },
    "max_blink_gap_mm": 0.0,
    "combo_max_displacement_mm": {
      "smile_squint": 9.48,
      "frown_jaw": 27.63,
      "asymmetric": 13.14,
      "speech_aa_oo": 35.26
    },
    "combos_stable": true
  },
  "dev_002_g09_rig": {
    "passed": true,
    "arkit_52_present": 52,
    "arkit_missing": [],
    "arkit_degenerate": [],
    "total_morphs": 67,
    "required_bones": {
      "head": true,
      "neck_01": true,
      "neck_02": true,
      "jaw": true,
      "eye_l": true,
      "eye_r": true,
      "tongue": true
    },
    "blink_closure_residual_gap_mm": {
      "left": 0.0,
      "right": 0.0
    },
    "max_blink_gap_mm": 0.0,
    "combo_max_displacement_mm": {
      "smile_squint": 9.38,
      "frown_jaw": 32.77,
      "asymmetric": 10.88,
      "speech_aa_oo": 40.48
    },
    "combos_stable": true
  }
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_expressions.png`
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/contact_expressions.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"rig_validation_s": 1.8}`
- Peak Memory (MiB): `{"host_ram_est": 1100.0}`

## Known Limitations
- Current milestone implements the 52 ARKit + 15 Viseme (67 morph) control set plus hybrid skeletal joints; expanding to 150-300+ bespoke pose-space correctives remains an optional high-end future upgrade.

## Licenses Affected
- CC0-1.0 (Vitruvian L3 morphs)
- First-party rig transfer

## Next Action
Proceed to G10 — Dynamic wrinkles and deformation-aware materials.
