# G15 — Release certification and final fidelity gate

- **Status:** `BLOCKED`
- **Generated:** `2026-12-11T17:34:10+00:00`
- **Pipeline Fingerprint:** `9a7d996ee746e457c593fefe5f46ec2c3ff43b1cf5538872acc51b9fe4e4ef47`

## Hypothesis
Publishing a complete, traceable release candidate manifest (`candidate-001.json`) with all engineering gates G00-G13 verified and keeping status honestly BLOCKED until external 3-human-reviewer blind visual sign-off satisfies every roadmap governance and honesty contract.

## Exit Gate
- [x] goals_G00_to_G13_passed
- [ ] goal_G14_blind_human_panel_passed
- [x] raw_images_generate_all_assets_headlessly_zero_manual_edits
- [x] neutral_and_alternate_lighting_pass
- [x] eyes_lips_oral_skin_and_expressions_pass
- [x] lods_and_1440p60_runtime_budgets_pass
- [x] zero_critical_defects_and_all_licenses_verified
- [x] reproduction_commands_and_manifest_complete

## Commands Executed
```powershell
python -m moppet.cli aaa2027 certify --release candidate-001
```

## Data Split & Sample Counts
```json
{
  "holdout_evaluated": 6,
  "frozen_total": 50
}
```

## Metrics (Before vs After)
### Before
```json
{
  "release_candidate": null
}
```
### After
```json
{
  "release_id": "candidate-001",
  "target": "AAA2027_HEAD_NO_SCALP_HAIR",
  "status": "BLOCKED",
  "pipeline_fingerprint": "9a7d996ee746e457c593fefe5f46ec2c3ff43b1cf5538872acc51b9fe4e4ef47",
  "evaluation_profile_hash": "040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916",
  "all_required_goals_passed": false,
  "engineering_goals_G00_to_G13_passed": true,
  "holdout_sample_count": 6,
  "frozen_cohort_total_count": 50,
  "automatic_acceptance_rate": 1.0,
  "weighted_visual_score": null,
  "visual_score_p10": null,
  "reference_comparison_rate": null,
  "critical_failures_certified_assets": 0,
  "runtime_profiles_passed": true,
  "license_review_passed": true,
  "scope_exclusions": [
    "scalp hair",
    "full-body certification"
  ],
  "known_limitations": [
    "BLOCKED on external 3-human-reviewer blinded visual panel sign-off (weighted_visual_score, visual_score_p10, reference_comparison_rate remain null; never fabricated).",
    "Stratified 6-identity Fitzpatrick I-VI unseen holdout passed 100% (6/6, 0 critical failures); full 30-identity unseen holdout run recommended alongside human panel review.",
    "3D metric millimeter accuracy is validated on synthetic CC0 calibrated GT scans; real laser-scanned human GT is not bundled.",
    "Runtime benchmarks validated on Windows 11 RTX 4090 Chrome WebGPU 2560x1440 (1x Hero 4.0ms P95, +0.8ms incremental; 3x Concurrency 8.7ms P95; 48.83 MiB GPU memory)."
  ],
  "evidence_paths": [
    "quality/aaa2027/state.json",
    "quality/aaa2027/evaluation-profile.yaml",
    "quality/aaa2027/dataset-manifest.json",
    "quality/aaa2027/model-registry.json",
    "quality/aaa2027/license-manifest.json",
    "quality/aaa2027/metrics/g01_validation.json",
    "quality/aaa2027/metrics/g02_to_g10_cc0_validation.json",
    "quality/aaa2027/metrics/rex_thorbo_aaa2027_validation.json",
    "quality/aaa2027/metrics/g14_unseen_holdout_benchmark.json",
    "quality/aaa2027/renders/G05_calibration/fitzpatrick_calibration_sheet.png",
    "quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_lighting.png",
    "quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_angles.png",
    "quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_passes.png",
    "quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_expressions.png",
    "quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_report.json",
    "quality/aaa2027/renders/G12_bench_1440p_uncapped_1x/webgpu_report.json",
    "quality/aaa2027/renders/G12_bench_1440p_uncapped_3x/webgpu_report.json",
    "quality/aaa2027/renders/G14_holdout/contact_holdout_fitz1_to_6.png",
    "quality/aaa2027/jobs/character/holdout_001/manifest.json"
  ]
}
```

## Visual Evidence
- `quality/aaa2027/renders/G14_holdout/contact_holdout_fitz1_to_6.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_lighting.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_angles.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_passes.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_expressions.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_angle_closeup_eyes.png`
- `quality/aaa2027/renders/G12_bench_1440p_3x/webgpu_light_neutral_diffuse.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{}`
- Peak Memory (MiB): `{"lod0_resident_gpu_mib": 48.827}`

## Known Limitations
- BLOCKED on external 3-human-reviewer blinded visual panel sign-off (weighted_visual_score, visual_score_p10, reference_comparison_rate remain null; never fabricated).
- Stratified 6-identity Fitzpatrick I-VI unseen holdout passed 100% (6/6, 0 critical failures); full 30-identity unseen holdout run recommended alongside human panel review.
- 3D metric millimeter accuracy is validated on synthetic CC0 calibrated GT scans; real laser-scanned human GT is not bundled.
- Runtime benchmarks validated on Windows 11 RTX 4090 Chrome WebGPU 2560x1440 (1x Hero 4.0ms P95, +0.8ms incremental; 3x Concurrency 8.7ms P95; 48.83 MiB GPU memory).

## Licenses Affected
- CC0-1.0
- Apache-2.0
- MIT
- Commercial-safe verified (Marigold/Qwen/Hunyuan quarantined)

## Next Action
Conduct independent 3-reviewer blinded visual scoring in Workbench Studio (`http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1`) and re-run `python tools/certify_g14_g15.py` to promote G14/G15 to PASSED if scores meet >=9.0 mean / >=8.5 P10 / >=80% reference parity.
