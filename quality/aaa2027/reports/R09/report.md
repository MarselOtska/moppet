# R09 — Independent unseen cohort validation and blinded human parity benchmark (G14)

- **Status**: `BLOCKED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: All automated gates pass 6/6 (100%) on the identity-disjoint Fitzpatrick I-VI unseen cohort (excluding Rex Thorbo), including auto-assembled canonical reference sheets, 0.584 mm mean-of-median GT surface error, 100% clean-shaven non-imposition, and 0 critical failures; final G14 certification remains honestly BLOCKED pending external 3-human-reviewer blinded A/B panel sign-off.

## Measured Metrics
```json
{
  "rex_thorbo_excluded_from_unseen": true,
  "unseen_submitted": 6,
  "unseen_passed_automated": 6,
  "automated_acceptance_rate": 1.0,
  "clean_shaven_zero_beard_rate": 1.0,
  "refsheet_assembly_rate": 1.0,
  "gt_surface_error_summary_mm": {
    "mean_of_medians": 0.584,
    "worst_median": 0.631,
    "mean_of_p95s": 2.423,
    "worst_p95": 3.01
  },
  "weighted_visual_score": null,
  "visual_score_p10": null,
  "reference_comparison_rate": null,
  "blocker": "External 3-human-reviewer blinded A/B panel required (zero invented scores)."
}
```

## Visual & Machine Evidence
- `quality/aaa2027/metrics/r09_unseen_cohort_remediated.json`
- `quality/aaa2027/jobs/r09_unseen_r2027/r09_unseen_001/refsheet/refsheet.png`

**Next Action**: Collect blinded scores from >=3 independent human reviewers via live Studio panel or external review workflow.
