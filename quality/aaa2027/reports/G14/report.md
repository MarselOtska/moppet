# G14 — Blind evaluation and automated regression validation

- **Status:** `BLOCKED`
- **Generated:** `2026-12-11T17:34:10+00:00`
- **Pipeline Fingerprint:** `9a7d996ee746e457c593fefe5f46ec2c3ff43b1cf5538872acc51b9fe4e4ef47`

## Hypothesis
Running cold, uninformed-neutral headless evaluations across unseen Fitzpatrick I-VI holdout subjects alongside deliberate CI defect-injection tests validates cross-identity generalization and regression detection, while strictly reserving human-panel parity claims until independent human reviewers complete blinded scoring.

## Exit Gate
- [x] frozen_50_identity_cohort_independent_zero_leakage
- [x] automated_unseen_holdout_hard_gates_and_zero_critical_failures
- [x] ci_catches_deliberately_introduced_defects_all_domains
- [x] failed_or_low_confidence_outputs_cannot_be_promoted
- [ ] independent_3_human_reviewer_blind_panel_complete

## Commands Executed
```powershell
pytest tests/unit/test_g01_normalize.py tests/unit/test_g02_g03_geometry.py tests/unit/test_g04_g05_skin_pbr.py tests/unit/test_g13_dag_and_faults.py tests/unit/test_g14_ci_defect_injection.py -q
python eval/check_thresholds.py
python tools/run_g14_holdout_benchmark.py
```

## Data Split & Sample Counts
```json
{
  "frozen_cohort_total": 50,
  "splits": {
    "cc0_gt_dev": {
      "count": 20,
      "fitzpatrick": {
        "Fitzpatrick_5": 4,
        "Fitzpatrick_6": 4,
        "Fitzpatrick_1": 3,
        "Fitzpatrick_2": 3,
        "Fitzpatrick_3": 3,
        "Fitzpatrick_4": 3
      },
      "age_brackets": {
        "20-29": 4,
        "30-44": 4,
        "45-59": 8,
        "60+": 4
      }
    },
    "cc0_gt_holdout": {
      "count": 20,
      "fitzpatrick": {
        "Fitzpatrick_3": 4,
        "Fitzpatrick_4": 4,
        "Fitzpatrick_5": 3,
        "Fitzpatrick_6": 3,
        "Fitzpatrick_1": 3,
        "Fitzpatrick_2": 3
      },
      "age_brackets": {
        "20-29": 4,
        "30-44": 4,
        "45-59": 8,
        "60+": 4
      }
    },
    "cc0_gt_final_unseen": {
      "count": 10,
      "fitzpatrick": {
        "Fitzpatrick_1": 2,
        "Fitzpatrick_2": 2,
        "Fitzpatrick_3": 2,
        "Fitzpatrick_4": 2,
        "Fitzpatrick_5": 1,
        "Fitzpatrick_6": 1
      },
      "age_brackets": {
        "20-29": 2,
        "30-44": 2,
        "45-59": 4,
        "60+": 2
      }
    },
    "real_reference_packs": 3,
    "legacy_tier_b_gt": 5
  },
  "cold_unseen_holdout_evaluated": 6,
  "human_blind_reviewers_logged": 0
}
```

## Metrics (Before vs After)
### Before
```json
{
  "baseline_unseen_holdout_benchmark": "none",
  "baseline_ci_defect_injection_suite": "none"
}
```
### After
```json
{
  "automated_hard_gate_acceptance_rate": 1.0,
  "accepted_count": 6,
  "failed_count": 0,
  "critical_failures_total": 0,
  "bootstrap_95ci": {
    "surface_median_mm": {
      "mean": 0.5643,
      "median": 0.5873,
      "ci95_lo": 0.4996,
      "ci95_hi": 0.63,
      "min": 0.4382,
      "max": 0.6756
    },
    "surface_p95_mm": {
      "mean": 1.9574,
      "median": 1.9716,
      "ci95_lo": 1.6343,
      "ci95_hi": 2.2805,
      "min": 1.322,
      "max": 2.6068
    },
    "dinov2_identity_cosine": {
      "mean": 0.8492,
      "median": 0.8477,
      "ci95_lo": 0.8112,
      "ci95_hi": 0.8874,
      "min": 0.7779,
      "max": 0.9319
    },
    "blink_gap_mm": {
      "mean": 0.0005,
      "median": 0.0,
      "ci95_lo": 0.0,
      "ci95_hi": 0.0015,
      "min": 0.0,
      "max": 0.003
    }
  },
  "subgroup_by_fitzpatrick": {
    "Fitzpatrick_1": {
      "id": "holdout_005",
      "accepted": true,
      "median_mm": 0.6297,
      "p95_mm": 2.2633,
      "dinov2": 0.8107,
      "blink_gap_mm": 0.0
    },
    "Fitzpatrick_2": {
      "id": "holdout_006",
      "accepted": true,
      "median_mm": 0.4382,
      "p95_mm": 1.322,
      "dinov2": 0.7779,
      "blink_gap_mm": 0.0
    },
    "Fitzpatrick_3": {
      "id": "holdout_001",
      "accepted": true,
      "median_mm": 0.4679,
      "p95_mm": 1.6094,
      "dinov2": 0.8243,
      "blink_gap_mm": 0.0
    },
    "Fitzpatrick_4": {
      "id": "holdout_002",
      "accepted": true,
      "median_mm": 0.5892,
      "p95_mm": 2.0123,
      "dinov2": 0.871,
      "blink_gap_mm": 0.003
    },
    "Fitzpatrick_5": {
      "id": "holdout_003",
      "accepted": true,
      "median_mm": 0.5854,
      "p95_mm": 2.6068,
      "dinov2": 0.8796,
      "blink_gap_mm": 0.0
    },
    "Fitzpatrick_6": {
      "id": "holdout_004",
      "accepted": true,
      "median_mm": 0.6756,
      "p95_mm": 1.9308,
      "dinov2": 0.9319,
      "blink_gap_mm": 0.0
    }
  },
  "worst_cases": {
    "highest_surface_p95_mm": "holdout_003",
    "lowest_dinov2_identity": "holdout_006"
  },
  "independent_human_panel_weighted_score": null,
  "independent_human_panel_p10": null,
  "independent_human_panel_ref_comparison_rate": null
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
- Timings (s): `{"holdout_6_fitzpatrick_benchmark_s": 1441.43}`
- Peak Memory (MiB): `{"gpu_rtx4090_vram_est": 6800.0}`

## Known Limitations
- Independent 3-human-reviewer blinded visual ratings are NOT fabricated by automated agents (per Rule 9 & Appendix C); human panel fields remain null until external reviewers score candidates via Workbench Studio.
- Cold unseen holdout execution evaluated a stratified 6-identity Fitzpatrick I-VI slice (100% pass, 0 critical failures) from the frozen 50-identity cohort; scaling to all 30 holdout+final_unseen identities is supported directly via `tools/run_g14_holdout_benchmark.py`.
- On fair Fitzpatrick I-III CC0 subjects, ratio delighting slightly cools/desaturates warm chroma (~5-8%); chroma-preserving delighting calibration is a clean post-v1 enhancement.
- Real-world calibrated 3D laser-scan GT (e.g. Multiface/Digital Emily) is not redistributed in-repo; metric mm error is reported strictly on synthetic CC0 calibrated GT scans.

## Licenses Affected
- CC0-1.0
- Apache-2.0
- MIT
- User-authorized internal reference packs (no external redistribution)

## Next Action
Complete blinded 3-human-reviewer visual scoring via Workbench Studio (http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1) and run full 30-identity unseen holdout batch to unblock G14/G15 certification.
