# G00 — Repository audit, baseline and evaluation harness

- **Status:** `PASSED`
- **Generated:** `2026-12-11T14:59:17+00:00`
- **Pipeline Fingerprint:** `41b581646274c738863aa9fd4647c8c4cb14ca94ae4d61b28d590c18375ba3e5`

## Hypothesis
Audit the existing moppet image-to-3D pipeline, freeze a diverse identity-disjoint evaluation cohort, audit model/asset licenses, establish headless Cycles OptiX + WebGPU directed-lighting baselines, and quantify exact root-cause fidelity bottlenecks.

## Exit Gate
- [x] headless_invocation_verified
- [x] reproducible_baseline_recorded
- [x] frozen_disjoint_dataset_zero_leakage
- [x] versioned_profile_and_budgets
- [x] license_registry_and_quarantine_complete
- [x] measurable_shortcomings_documented

## Commands Executed
```powershell
moppet doctor
pytest tests/unit/ -q
Workbench npm test (557/557 passed)
moppet aaa2027 audit --res 512 --samples 20
ensure_frozen_dataset(n_dev=20, n_holdout=20, res=512, samples=16, force_regenerate=True)
node tools/webgpu_studio_check.mjs --asset out/rexThorbo_bald_clean_v5/03_skin/skin_baked.glb --out quality/aaa2027/baselines/rex_thorbo_webgpu --suite full --benchmark
```

## Data Split & Sample Counts
```json
{
  "cc0_gt_dev": 20,
  "cc0_gt_holdout": 20,
  "real_reference_packs": 3,
  "legacy_tier_b_gt": 5,
  "identity_leakage_passed": true
}
```

## Metrics (Before vs After)
### Before
```json
{
  "visual_estimate_only": "Unverified ~2018-2020 screenshot hypothesis"
}
```
### After
```json
{
  "rex_thorbo_cycles_relighting": {
    "hard_side_lr_luminance_ratio": 3.0557,
    "hard_side_lr_diff": 0.3376,
    "neutral_vs_hard_side_mae": 0.2225,
    "backlight_ear_red_over_blue": 1.0994
  },
  "vela_marr_cycles_relighting": {
    "hard_side_lr_luminance_ratio": 2.9299,
    "hard_side_lr_diff": 0.3357,
    "neutral_vs_hard_side_mae": 0.2262,
    "backlight_ear_red_over_blue": 0.8899
  },
  "rex_thorbo_mesh_checks_passed": false,
  "rex_thorbo_eyebrow_nonmanifold": true,
  "rex_thorbo_blendshape_verdict": {
    "pass": false,
    "reasons": [
      "inverted_new: 3",
      "self_intersection_new: 5",
      "penetration: 44",
      "ROM not run: run_rom=False"
    ]
  },
  "vela_marr_blendshape_verdict": {
    "pass": false,
    "reasons": [
      "inverted_new: 3",
      "self_intersection_new: 5",
      "penetration: 36",
      "ROM not run: run_rom=False"
    ]
  },
  "rex_thorbo_webgpu": {
    "passed": true,
    "p50_ms": 16.7,
    "p95_ms": 16.8,
    "p99_ms": 33.4,
    "max_samplers": 10,
    "rig_check_ok": true,
    "tris": 123516,
    "morphs": 67,
    "bones": 53
  },
  "root_cause_bottlenecks": [
    "W-403 flat skin_normal.png (no photo normals / no displacement)",
    "Hardcoded lavender SSS radius (0.72, 0.50, 0.88) -> rex backlight R/B=1.0994",
    "W-402 zeroed cornea/eye_occlusion/tearline/eyebrow alpha; non-manifold 80-tri eyebrows",
    "W-405 baked 62% upper-lid shadow in iris_albedo.png",
    "W-408 baked AgX display grade in skin_albedo.png; coarse 512px zone masks (W-406)",
    "MPFB2 4.85% face_core UV share; missing eye_l/eye_r/jaw/tongue bones; blendshape checks FAIL",
    "W-101 broken hygiene glb_patch import & W-105 0.90x teeth shrink",
    "W-411 unscaled DT anchor weight; W-501 disconnected wrinkles/LODs/sculpt_cycles"
  ]
}
```

## Visual Evidence
- `quality\aaa2027\evaluation-profile.yaml`
- `quality\aaa2027\asset-schema.json`
- `quality\aaa2027\model-registry.json`
- `quality\aaa2027\license-manifest.json`
- `quality\aaa2027\dataset-manifest.json`
- `quality\aaa2027\baselines\g00_audit_summary.json`
- `quality\aaa2027\baselines\g00_asset_diagnostics.json`
- `quality\aaa2027\baselines\rex_thorbo_baseline\contact_lighting.png`
- `quality\aaa2027\baselines\rex_thorbo_baseline\contact_angles.png`
- `quality\aaa2027\baselines\rex_thorbo_baseline\contact_passes.png`
- `quality\aaa2027\baselines\rex_thorbo_baseline\contact_expressions.png`
- `quality\aaa2027\baselines\vela_marr_baseline\contact_lighting.png`
- `quality\aaa2027\baselines\rex_thorbo_webgpu\webgpu_report.json`
- `quality\aaa2027\baselines\rex_thorbo_webgpu\webgpu_light_neutral_diffuse.png`
- `quality\aaa2027\baselines\rex_thorbo_webgpu\webgpu_light_backlight.png`
- `quality\aaa2027\baselines\rex_thorbo_webgpu\webgpu_angle_closeup_eyes.png`

## Failed Cases
- `{"asset": "rex_thorbo_baseline", "issue": "blendshape_checks FAILED (3 inverted, 5 SI, 44 penetrations); eyebrow mesh non-manifold (6 zero-area faces)"}`
- `{"asset": "vela_marr_baseline", "issue": "blendshape_checks FAILED (3 inverted, 5 SI, 36 penetrations); eyebrow mesh non-manifold (6 zero-area faces)"}`

## Timings & Peak Memory
- Timings (s): `{"cycles_audit": 308.91, "cc0_cohort_40": 152.69, "webgpu_suite": 26.0}`
- Peak Memory (MiB): `{"gpu_vram_cap": 20480.0, "gpu_total": 24564.0}`

## Known Limitations
- Calibrated 3D metric geometry and paired relighting GT use synthetic CC0 Vitruvian renders; real user reference packs lack 3D scan ground truth.
- Independent 3-human-reviewer panel cannot be fabricated in software; Workbench Studio provides interactive review UI for G14/G15.

## Licenses Affected
- CC0-1.0 (Vitruvian base, MPFB2/MakeHuman)
- Apache-2.0 (MediaPipe FaceLandmarker, DINOv2)
- MIT (Three.js r187, directed-lighting, Directed Workbench)
- QUARANTINED from release: Marigold OpenRAIL++, Qwen 2.1, Hunyuan3D/Direct3D

## Next Action
Proceed to G01 (Input normalization, identity preservation and multi-view consistency).
