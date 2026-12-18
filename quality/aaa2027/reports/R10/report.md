# R10 — Release certification candidate-002 (G15)

- **Status**: `BLOCKED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: All autonomous remediation goals R00-R08, reference-sheet-first architecture, unseen automated gates, shader byte-parity, and unit/regression suites pass on exact pipeline fingerprint; release candidate-002 is published as BLOCKED solely on the external blinded human review gate.

## Measured Metrics
```json
{
  "release_id": "candidate-002",
  "status": "BLOCKED",
  "autonomous_goals_passed": [
    "R00",
    "R01",
    "R02",
    "R03",
    "R04",
    "R05",
    "R06",
    "R07",
    "R08"
  ],
  "blocked_goals": [
    "R09",
    "R10"
  ],
  "scope_exclusions": [
    "scalp hair",
    "full-body certification"
  ]
}
```

## Visual & Machine Evidence
- `quality/aaa2027/release-manifests/candidate-002.json`
- `quality/aaa2027/remediation_state.json`
- `quality/aaa2027/state.json`

**Next Action**: Complete independent human blind evaluation to transition candidate-002 from BLOCKED to PASSED.
