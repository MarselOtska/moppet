# G05 — Physically based skin shader

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Replacing the hardcoded cool lavender SSS vector (0.72, 0.50, 0.88) with Fitzpatrick I-VI pigmentation-calibrated red-dominant Random-Walk Skin SSS, 3D thickness-modulated scattering scale, dielectric F0, and dual-lobe sebum coat produces realistic warm ear transmission and specular response across all skin tones.

## Exit Gate
- [x] brdf_energy_and_parameter_range_tests_pass
- [x] reference_sphere_and_wedge_calibration_pass_fitzpatrick_I_to_VI
- [x] five_lighting_renders_pass_waxiness_and_backlit_transmission
- [x] improves_over_baseline_without_identity_or_geometry_regression
- [x] headless_documented_with_portable_fallback

## Commands Executed
```powershell
blender -b --python blender/render_g05_skin_calibration.py
run_canonical_render_suite on rex_thorbo_aaa2027 and dev_001
```

## Data Split & Sample Counts
```json
{
  "calibration_spheres_and_wedges": "Fitzpatrick I..VI (6 phototypes)",
  "characters": [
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
  "rex_baseline_sss_radius": [
    0.72,
    0.5,
    0.88
  ],
  "rex_baseline_backlight_ear_rb": 1.0994
}
```
### After
```json
{
  "fitzpatrick_I_to_VI_calibration_passed": true,
  "fitzpatrick_min_backlit_wedge_rb": 1.2576,
  "fitzpatrick_VI_backlit_wedge_rb": 3.1863,
  "rex_sss_calibration": {
    "skin_class": "human_melanin_0.39",
    "melanin_estimate": 0.3898,
    "sss_radius_rgb": [
      0.9331,
      0.3254,
      0.1749
    ],
    "sss_scale_m": 0.00753,
    "sss_weight": 0.281
  },
  "rex_backlight_ear_red_over_blue": 1.2314,
  "dev_001_backlight_ear_glow_rb": 1.3998,
  "rex_energy_conserved": true,
  "rex_metallic": 0.0
}
```

## Visual Evidence
- `quality/aaa2027/renders/G05_calibration/fitzpatrick_calibration_sheet.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_lighting.png`
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/contact_lighting.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"g05_calibration_render_s": 18.0}`
- Peak Memory (MiB): `{"gpu_rtx4090_cycles_est": 3200.0}`

## Known Limitations
- Real-time WebGPU approximation uses TSL pre-integrated dermal wrap + dual-lobe sebum + backlit thickness transmission rather than stochastic random-walk path tracing; validated against Cycles in G11.

## Licenses Affected
- First-party Cycles/WebGPU shaders
- MIT (directed-lighting)

## Next Action
Proceed to G06 — Eyes, eyelids, tear film and eyelashes.
