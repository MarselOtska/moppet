# R07 — Muscle-informed facial mechanics and morph-strain-driven dynamic skin (G09, G10)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Upgrading FACS recipes with Vitruvian CC0 L3 muscle morphs for Duchenne cheek/lower-lid elevation and coupling dynamic wrinkle weights directly to active morph strain eliminates mechanical lip-only smiles (cheek/mouth ratio 0.496 >= 0.24) and disconnected wrinkle sliders.

## Measured Metrics
```json
{
  "g09_rig": {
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
      "smile_squint": 9.77,
      "frown_jaw": 24.23,
      "asymmetric": 10.36,
      "speech_aa_oo": 27.37
    },
    "combos_stable": true
  },
  "g10_wrinkles": {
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
  "smile_cheek_coordination": {
    "check": "smile_cheek_coordination",
    "passed": true,
    "mouth_motion_l1": 0.07305,
    "cheek_lower_lid_motion_l1": 0.03625,
    "cheek_to_mouth_ratio": 0.496
  }
}
```

## Visual & Machine Evidence
- `quality/aaa2027/renders/R2027_rex_webgpu/contact_webgpu_expressions.png`

**Next Action**: Proceed to R08.
