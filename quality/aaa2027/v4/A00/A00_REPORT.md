# A00 — Truthful gates and frozen evidence: implementation report

Status: **SELF_CHECKED → READY_FOR_INDEPENDENT_QA** (claude + antigravity). This is not a pass.

Independent review (Codex) decides whether A00 passes. A00 is an evaluation pass, not a visual certification. All dispositions below come from `moppet.v4.evidence/1` records and are recomputed from their hashes on every read.

## What changed

1. **Frozen inputs.** `tools/v4/a00_freeze.py` verified all 263 audit `ASSET_MANIFEST.json` entries (0 changed, 0 missing). It fingerprinted the source (218 files) and archived the pre-V4 ledgers to `quality/aaa2027/v4/history/*.pre_v4`. The archives are never overwritten. Output: `freeze_manifest.json`.
2. **Reopened ledgers.** `tools/v4/a00_reopen.py` made these changes:
   - G00–G13 `PASSED` → `REGRESSION`, each with a `reopened_v4` record naming the CB issues.
   - R00–R08 → `REOPENED_V4`.
   - The next-iteration R*.1 `VISUAL_PASS` → `REOPENED_V4`; `historical_claim` is kept.

   Thresholds are unchanged: the profile hash is `040c701a…c916`, checked by `A00.profile.unchanged`.
3. **Criterion registry.** `src/moppet/aaa2027/v4/criteria.py` defines canonical IDs with unit, denominator, frame, sample domain and audit issues.
   - Each threshold is read from the frozen profile.
   - A plan value is used only where the profile has none; those are marked `plan_v4` or `plan_v4_proposed`.
   - Proxies and visual criteria are typed separately.
4. **Evidence records and dispositions.** `src/moppet/aaa2027/v4/evidence.py` checks every record and rejects it when:
   - any subject, evaluator, evaluator-dependency or artifact hash is stale or missing;
   - the record was made against a different profile;
   - the unit is wrong;
   - it uses a proxy criterion;
   - a visual criterion carries an implementation role;
   - it claims a pass on partial coverage;
   - its claimed decision disagrees with the computed one.

   Dispositions: `VERIFIED_*` (qa or panel), `SELF_CHECKED_*` (implementation), or `INSUFFICIENT_EVIDENCE`.
5. **Goal ledger.** `quality/aaa2027/v4/goal_ledger.json` holds A00–A12 and is written through `moppet.aaa2027.v4.ledger`. Its guards:
   - The implementation role cannot write `INDEPENDENT_*` or `CERTIFIED`.
   - QA must cite an existing review file.
   - Dependencies are tracked with `provisional_on`.
   - Every experiment is kept, failed ones included.
6. **Publisher.** `tools/publish_next_iteration_reports.py` no longer writes a literal `VISUAL_PASS`, and no longer claims `thresholds_match_brief: True`. Status is derived from v4 dispositions, so it stays `REOPENED_V4` until a visual criterion is `VERIFIED_PASS`. A scan enforces this (`A00.publisher.no_literal_verdicts`).
7. **Legacy validators labelled.** The `src/moppet/rig/aaa2027_validators.py` validators (apex gaze, aggregate oral count, percentile lid gap, brow median, wrinkle ramps) now return `passed: False` and `predicate_class: PROXY`. Each keeps its old answer in `proxy_passed` and names the v4 criteria that replace it, so the orchestrator's final QA can no longer pass on proxies.
8. **Geometry replay** (`tools/v4/a00_replay.py`, v3), running on the exported GLBs with exact morph + LBS posing:
   - strict crossings (shared-vertex exclusion, two-sided straddle plus edge hit);
   - new pairs against rest;
   - visible lid-edge closure gap;
   - socket-cap exposure;
   - oral labels and rigidity;
   - LOD continuity;
   - three.js r187 morph-texture bytes.
9. **Controls** (`tools/v4/a00_controls.py`):
   - eye-assembly well-formedness (CB-06: pupil axis and rim circularity from dense iris-texture sampling, iris enclosure, corneal protrusion, winding);
   - UV-seam ΔE on head and neck, and neck-band ΔE (CB-03).
10. **Runtime fixtures** (antigravity; `tools/v4/runtime/*.mjs`, Workbench branch `v4-a00-runtime`):
    - CB-08 control order;
    - CB-16 live morph allocation;
    - CB-17 ten-cycle reload;
    - CB-20 exact camera presets and canonical 85 mm HFOV, plus AOV labels.

    Also from antigravity: A01 cache integrity (12 fault cases).
11. **Canonical scene.** `canonical_scene.json` is derived from the profile and records its hash. Radiance passes and parameter previews are listed separately.

## NI v2 (the audited asset) — computed dispositions

Reproduce with:

```
python -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/A00/replay/rex_thorbo_ni_v2 quality/aaa2027/v4/A00/controls/rex_thorbo_ni_v2 quality/aaa2027/v4/runtime/evidence quality/aaa2027/v4/A00/checks quality/aaa2027/v4/A01
```

| Criterion | Value | Threshold | Disposition | Audit fixture |
|---|---:|---:|---|---|
| G02.skin.self_crossing_pairs_rest | 318 | 0 | SELF_CHECKED_FAIL | CB-02 (matches the audit exactly) |
| G09.skin.new_crossing_pairs_vs_rest | 2,847 (squint) | 0 | SELF_CHECKED_FAIL, partial coverage | CB-07 |
| A04.lid.max_closure_gap_mm | 5.317 | 0.5 | SELF_CHECKED_FAIL | **CB-07** (visible lid edges, no canthal trim) |
| A04.lid.socket_cap_exposed_verts | 483 | 0 | SELF_CHECKED_FAIL | **CB-07 / CB-08** |
| A03.control_order.max_abs_weight_delta | 0.682 | 1e-6 (proposed) | SELF_CHECKED_FAIL | **CB-08** (runtime) |
| A05.oral.parts_labelled | false | true | SELF_CHECKED_FAIL | **CB-11** |
| A05.oral.dental_nonrigid_mm | 9.669 | 0.05 (proposed) | SELF_CHECKED_FAIL, partial coverage | CB-11 |
| A07.lod.facial_controls_retained / fiber_continuity / oral_present | false / false / false | true | SELF_CHECKED_FAIL | **CB-15** |
| A07.mem.morph_texture_mib | 317.8 static / 319.3 live | 256 | SELF_CHECKED_FAIL | CB-16 |
| A07.mem.reload_growth_pct / texture_count_growth | 145.7 % / +80 | 5 % / 0 | SELF_CHECKED_FAIL | CB-17 |
| A08.skin.uv_seam_de_p99 / neck_band_de_max | 4.51 / 5.27 | 3.0 / 4.0 (proposed) | SELF_CHECKED_FAIL | CB-03 |
| A04.eye.assembly_well_formed | true | true | SELF_CHECKED_PASS | CB-06 control (real eyes are well formed; synthetic malformed eyes fail) |
| A00.profile.unchanged, A00.publisher.no_literal_verdicts | true | true | SELF_CHECKED_PASS | CB-19 |
| A01.cache.tampered_reuse | 0 of 12 | 0 | SELF_CHECKED_PASS | CB-18 (antigravity) |
| VISUAL.* (7 criteria) | — | — | INSUFFICIENT_EVIDENCE | QA or panel only |

The four P0 fixtures (CB-07, CB-08, CB-11, CB-15) each fail their intended check.

### Baselines (same evaluators; every record accepted, none stale)

| Criterion | NI v2 | R2027 | NI v1 | aaa2027 |
|---|---:|---:|---:|---:|
| G02 rest crossing pairs | 318 | 322 | 327 | 227 |
| G09 new pairs vs rest (worst pose) | 2,847 | 857 | 762 | 589 |
| A04 closure gap, mm | 5.317 | 3.154 | 2.137 | 3.892 |
| A04 socket-cap exposed verts | 483 | 40 | 33 | 20 |
| A05 dental non-rigid, mm (partial) | 9.669 | 9.018 | 9.669 | 10.303 |
| A07 morph texture, MiB | 317.8 FAIL | 217.3 pass | 286.2 FAIL | 181.1 pass |
| A08 seam ΔE P99 / neck band ΔE max | 4.51 / 5.27 | 14.56 / 14.05 | 9.11 / 4.09 | 10.42 / 27.06 |
| A04 eye assembly well formed | pass | pass | pass | pass |

No baseline passes A04, A05, A07 LOD, A08, G02 or G09. Every asset carries the same geometric defects; NI v2's are the worst.

## Controls (tests/unit/test_v4_a00_*.py)

- **Analytic geometry** (`test_v4_a00_geometry.py`):
  - a known 1 mm crossing depth;
  - separated, parallel, contact-within-epsilon and shared-vertex exclusions;
  - signed distance to a sphere;
  - aperture margin and closure;
  - front-edge detection on overhanging lids, where a closed pose gives < 0.5 mm and an overlapping one fails;
  - socket-cap exposure;
  - rigid against bent oral parts;
  - morph bytes;
  - LOD continuity with and without declared fallbacks.
- **Evidence and ledger** (`test_v4_a00_evidence.py`):
  - a valid record is accepted;
  - stale subject, evaluator, evaluator dependency or artifact is rejected;
  - a profile mismatch is rejected;
  - a fabricated decision is rejected;
  - a visual criterion without QA is rejected;
  - a pass on partial coverage is rejected, while a fail on partial coverage is allowed;
  - a proxy gives INSUFFICIENT;
  - QA overrides implementation;
  - the ledger role guards hold;
  - the publisher scan catches a planted literal.
- **Malformed iris and skin seam/band** (`test_v4_a00_controls.py`):
  - a well-formed synthetic eye passes with known pupil radius and protrusion;
  - elliptical pupil, off-axis pupil, iris outside the cornea, flat cornea, inverted winding, missing eye and mismatched pupils each fail for their own reason;
  - smooth skin passes;
  - a mismatched seam and a painted band fail, and the band is located.
- **NI v2 negative fixture** (`test_v4_a00_ni_v2_negative.py`): the golden asset must keep failing CB-07, CB-11, CB-15 and CB-16.
- **Runtime** (antigravity): `test_v4_a00_runtime_*.py` and Node suites on `v4-a00-runtime`.

## Findings (all recorded in the ledger's experiments)

- **CB-07 and CB-08 share one geometric cause.**
  - NI v2 has no eye holes: 463 (L) / 483 (R) skin vertices sit inside the globe at rest, a hidden socket cap.
  - `eyeBlink`, `eyeLookDown` and `eyeSquint` move the whole cap outside the globe (up to 5.3 mm), stretching it across the eye as a membrane. That is the audit's smooth blink patch and flesh-coloured down-gaze cutout.
  - Meanwhile the visible lid edges stay apart: 1.9–2.6 mm across the middle of the eye, and 5.3 mm at the medial wall.
  - Diagnostic: `diagnostics/rex_thorbo_ni_v2_socket_cap.png`.
- **Where the full-margin closure breaks.** The base already fails at 2.10 mm (posterior ring measure). Face fitting (`blender/apply_face_fit.py`) reseats and scales the eye without retargeting the lid deltas, which takes it to 16.3 mm. A02/A04 own this.
- **The 318 neutral crossings are all upper lip through lower lip.**
  - Every pair is ≥ 7 vertex hops apart; none is a local fold.
  - They span the whole lip line at ≤ 0.47 mm depth.
  - The generic base already has 131; face fitting raises that to 318 (NI v2) / 322 (R2027).
  - This is not "intended lip contact".
- **Two A00 metric errors of mine, both corrected.**
  - v1 measured closure at the posterior ring (11.9 → 16.3 mm), not at the visible lid edges. v2 measures the visible edges; the ring gap stays in the report as a labelled diagnostic.
  - v2 kept the ring's convention of trimming one column at each canthus. On NI v2 the medial end of the opening is a near-vertical wall (7.0 mm open on the right at rest), so the trim hid exactly the column where the lids fail: 2.558 mm with the trim, 5.317 mm without. v3 does not trim front edges.
- **`fit_face` is not reproducible.** Two identical rebuilds differ by up to 2.56 mm (P99 0.80 mm) in the head and neck; golden is one draw from this noise. The cause is an unseeded CUDA Adam fit. Opt-in `MOPPET_DETERMINISTIC=1` gives bit-identical geometry (only 3 of 186,728 tangents differ, by ≤ 1°). `tools/v4/build_candidate.py` uses it by default; the pipeline default is a human/A01 decision.
- **Earlier eye-check attempts misfired.** The first pupil estimators wrongly failed R2027, whose dark brown iris has low contrast. The final estimator uses the log-luminance edge and a re-centred circle fit. All four golden assets' real eyes are well formed (rim CV ≤ 0.08, axis ≤ 0.4°).

## Remaining deficiencies and limits of this evaluation

- **Partial coverage.** G09 and A05 dental rigidity are `partial`: morph-only states, unlabelled oral parts. They can fail, never pass.
- **Visual criteria.** All `VISUAL.*` stay INSUFFICIENT until QA or the panel records them.
- **Proposed thresholds.** These have no profile key: A03 1e-6, A05 0.05 mm, A00 camera 0.05°, A08 seam 3.0 and band 4.0 ΔE76, A04 eye tolerances. They need QA acceptance and may only be tightened afterwards.
- **Evaluator scope.** The crossing replay covers head triangles at z ≥ 1.44 m and its pose set. Runtime gaze uses eye-bone rotation, which the antigravity fixtures cover.
- **CB-20 Workbench changes.** They live on the unmerged branch `v4-a00-runtime`. Merging is the human's call.

## Asset fingerprints (subjects of the evidence, sha256 of runtime/hero_lod0.glb)

| Asset | sha256 |
|---|---|
| rex_thorbo_ni_v2 | `3ec6b4ac264681732d912896c7f0c55b1d56f7f817bdfe092917e6c87729157b` |
| rex_thorbo_r2027 | `9677cec173bc105676e3dcbe0853a6dbec6c4c54942e62030047b684a05c753d` |
| rex_thorbo_ni_v1 | `7b740cb2edf09269728ab814e3ca80c6c5944f02a821093708add4f9869736a7` |
| rex_thorbo_aaa2027 | `537965264a7d89f64bc54ab753e52c950a4e8c1df10553c647c68bbe2a55f871` |

Every record also carries its own subject, evaluator, dependency and artifact hashes; source fingerprints are in `freeze_manifest.json`.

## Reproduction

```
$env:PYTHONPATH="src"
python tools/v4/a00_freeze.py
python tools/v4/a00_checks.py
python tools/v4/a00_replay.py rex_thorbo_ni_v2        # ~5 min; also rex_thorbo_r2027, rex_thorbo_ni_v1, rex_thorbo_aaa2027
python tools/v4/a00_controls.py rex_thorbo_ni_v2
python tools/v4/a00_socket_cap_figure.py rex_thorbo_ni_v2
node tools/v4/runtime/run_all_a00_runtime.mjs        # antigravity; Studio on :8793
python -m moppet.aaa2027.dag_service --verify-a01  # antigravity
python -m pytest tests/unit -m "not gpu"
python -m moppet.aaa2027.v4.ledger status
```
