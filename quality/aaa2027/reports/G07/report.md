# G07 — Lips, mouth, teeth, tongue and oral cavity

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Preserving all 67 ARKit/viseme morphs on the 17,548-triangle oral mesh with dedicated jaw/tongue bone weights, warm natural ivory enamel/mucosa shading, lip-specific roughness/vertical pleats, and overlap-only hygiene produces anatomically clean closed and open mouths.

## Exit Gate
- [x] closed_neutral_mouth_no_holes_or_teeth_bleed
- [x] open_mouth_exposes_plausible_teeth_tongue_gums
- [x] static_poses_preserve_lip_volume_zero_penetration
- [x] lip_roughness_and_micropleats_relightable
- [x] deterministic_controls_for_g09

## Commands Executed
```powershell
validate_oral_assembly(glb) on dev_001, dev_002, rex_thorbo_aaa2027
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
  "baseline_mouth_shape_keys": "dropped on extract (W-402/mouth)",
  "baseline_tooth_shrink": "blanket 0.90x (W-105)"
}
```
### After
```json
{
  "rex_g07_oral": {
    "passed": true,
    "oral_parts": [
      "rex_thorbo_aaa2027_mouth"
    ],
    "oral_total_triangles": 17548,
    "oral_morph_count": 67,
    "neutral_teeth_bleed_verts": 0,
    "jaw_open_vertical_range_mm": 27.12,
    "viseme_morph_count": 15,
    "has_jaw_bone": true,
    "has_tongue_bone": true
  },
  "dev_001_g07_oral_passed": true,
  "dev_002_g07_oral_passed": true
}
```

## Visual Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/expr_jaw_open.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/angle_closeup_eyes_lips.png`
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/expr_jaw_open.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"oral_validation_s": 0.9}`
- Peak Memory (MiB): `{"host_ram_est": 800.0}`

## Known Limitations
- Unobserved interior dentition on closed-mouth portraits uses canonical CC0 dental arches labeled as inferred rather than claiming personalized orthodontic scans.

## Licenses Affected
- CC0-1.0 (Vitruvian oral cavity)
- First-party code

## Next Action
Proceed to G08 — Tertiary detail, eyebrows and facial vellus hair.
