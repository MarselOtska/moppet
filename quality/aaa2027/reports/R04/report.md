# R04 — Ocular system, corneal optics, eyelid contact, gaze tracking, and clean blinks (G06, G09)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Tapering corner lash alpha, tightening eye_occlusion (removing sideShadow), transferring all 67 morphs to eye_tearline, adding sclera-guided iris centering, Blink-6-guided eyelid albedo lift, and rest-quaternion-preserving world-axis gaze/neck bone rotation achieves 0.0 mm blink seal and clean ±25° H / ±15° V gaze.

## Measured Metrics
```json
{
  "g06_eyes": {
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
          0.0331,
          -0.0422,
          1.635
        ],
        "radius_mm": 11.99,
        "plausible_human_radius": true,
        "cornea_clearance_mm": 0.124,
        "gaze_angles_tested": 7,
        "gaze_seated_ok": true
      },
      "right": {
        "center_m": [
          -0.0331,
          -0.0423,
          1.635
        ],
        "radius_mm": 11.99,
        "plausible_human_radius": true,
        "cornea_clearance_mm": 0.121,
        "gaze_angles_tested": 7,
        "gaze_seated_ok": true
      }
    }
  },
  "blink_closure_residual_gap_mm": {
    "left": 0.0,
    "right": 0.0
  },
  "scalp_specular_and_blink_smudge": {
    "check": "scalp_specular_and_blink_smudge",
    "passed": true,
    "scalp_clipped_specular_frac": 0.0,
    "blink_eyelid_black_smudge_frac": 0.0
  },
  "eye_tearline_morph_targets": 67
}
```

## Visual & Machine Evidence
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r04_eye_isolation.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/contact_webgpu_eyes_mouth.png`

**Next Action**: Proceed to R05.
