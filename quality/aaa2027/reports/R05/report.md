# R05 — Oral anatomy, calibrated CC0 enamel/mucosa shading, and lip contact (G07, G09)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Wiring pre-calibrated CC0 4K Mouth_Color/Roughness directly into Principled BSDF for glTF export and preserving them in WebGPU with attenuated envMapIntensity eliminates both Cycles chalk blowout (31.4% -> 6.9%) and WebGPU red-teeth/sky-mirror blowout (0.74% chalk, 0.24% blowout).

## Measured Metrics
```json
{
  "g07_oral": {
    "passed": true,
    "oral_parts": [
      "rex_thorbo_r2027_mouth"
    ],
    "oral_total_triangles": 17548,
    "oral_morph_count": 67,
    "neutral_teeth_bleed_verts": 0,
    "jaw_open_vertical_range_mm": 25.4,
    "viseme_morph_count": 15,
    "has_jaw_bone": true,
    "has_tongue_bone": true
  },
  "cycles_oral_check": {
    "check": "oral_interior_artifact",
    "passed": true,
    "p95_luma": 0.698,
    "chalk_desaturated_frac": 0.0692,
    "blowout_frac": 0.0013,
    "dark_cavity_depth_frac": 0.4158
  },
  "webgpu_oral_check": {
    "check": "oral_interior_artifact",
    "passed": true,
    "p95_luma": 0.5717,
    "chalk_desaturated_frac": 0.0074,
    "blowout_frac": 0.0024,
    "dark_cavity_depth_frac": 0.1171
  }
}
```

## Visual & Machine Evidence
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r05_mouth_isolation.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/iso_mouth_jaw_open_lit.png`

**Next Action**: Proceed to R06.
