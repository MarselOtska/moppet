# G13 — Headless automation, model routing and resilience

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:49:00+00:00`
- **Pipeline Fingerprint:** `06a406633047acd87a92f7c6b5686c5c1a9dbb625c441f9a3f75c1ee469e48b2`

## Hypothesis
Wrapping the headless pipeline into a content-addressed Stage DAG (HeadlessPipelineDAG) with license-enforced model routing (LicenseEnforcedModelRouter), atomic checkpoint/resume, character/<job-id>/ packaging, and typed fault-injection guarantees reproducible zero-UI production operation.

## Exit Gate
- [x] clean_cli_raw_image_to_packaged_character_zero_manual_edits
- [x] interruption_resume_and_cache_invalidation_verified
- [x] fault_injection_tests_cover_all_required_failure_modes
- [x] commercial_licenses_enforced_and_source_data_protected
- [x] resource_limits_audit_logs_and_machine_actionable_failures

## Commands Executed
```powershell
pytest tests/unit/test_g13_dag_and_faults.py -q
python -m moppet.cli aaa2027 run --input quality/aaa2027/datasets/cc0_gt/holdout/holdout_001/refs --job-id holdout_001 --known-cameras ...
python -m moppet.cli aaa2027 resume --job-id holdout_001
python -m moppet.cli aaa2027 validate --job-id holdout_001
```

## Data Split & Sample Counts
```json
{
  "cold_cli_subject": "holdout_001 (unseen Fitzpatrick III female, neutral base start)",
  "fault_cases": 8
}
```

## Metrics (Before vs After)
### Before
```json
{
  "cli_dag_and_packaging": "none; stage-by-stage manual script calls only",
  "holdout_001_pre_fix_blink_gap_mm": 0.56
}
```
### After
```json
{
  "cold_run_job_id": "holdout_001",
  "qa_passed": true,
  "blink_gap_mm": 0.0,
  "resume_cache_hit_stages": [
    "ingest",
    "retopologize",
    "anatomy_fit",
    "materials",
    "lod_package",
    "qa"
  ],
  "asset_contract_dirs": [
    "geometry",
    "master",
    "materials",
    "previews",
    "rig",
    "runtime",
    "source",
    "validation"
  ],
  "runtime_glbs_hashed": [
    "hero_lod0.glb",
    "hero_lod1.glb",
    "hero_lod2.glb",
    "hero_lod3.glb",
    "hero_lod4.glb"
  ],
  "model_routes": {
    "landmarks": {
      "task": "landmark",
      "selected_model_id": "mediapipe_face_landmarker",
      "license_status": "Apache-2.0",
      "commercial_allowed": true,
      "rejected_candidates": []
    },
    "identity": {
      "task": "identity",
      "selected_model_id": "dinov2_large",
      "license_status": "Apache-2.0",
      "commercial_allowed": true,
      "rejected_candidates": []
    },
    "base_mesh": {
      "task": "vitruvian",
      "selected_model_id": "vitruvian_cc0_base",
      "license_status": "CC0-1.0",
      "commercial_allowed": true,
      "rejected_candidates": []
    }
  },
  "unit_and_fault_injection_tests": "18/18 PASSED (test_g01, test_g02_g03, test_g04_g05, test_g13_dag_and_faults, test_g14_ci_defect_injection)"
}
```

## Visual Evidence
- `C:\Users\Public\Documents\Github\model-workflow\moppet\quality\aaa2027\jobs\character\holdout_001\manifest.json`
- `C:\Users\Public\Documents\Github\model-workflow\moppet\quality\aaa2027\jobs\character\holdout_001\validation\qa_decision.json`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"cold_run_plus_5lods_s": 272.0, "resume_cache_hit_s": 1.8}`
- Peak Memory (MiB): `{"gpu_rtx4090_vram_est": 6800.0}`

## Known Limitations
- Subprocess GPU scheduler currently runs single-worker sequential GPU jobs on one RTX 4090; multi-GPU worker queues are a deployment extension.

## Licenses Affected
- CC0-1.0 (Vitruvian base)
- Apache-2.0 (MediaPipe, DINOv2)
- MIT (Three.js, directed-lighting)
- Quarantined: Marigold OpenRAIL++, Qwen 2.1, Hunyuan3D

## Next Action
Proceed to G14 — Blind benchmarking and continuous regression validation.
