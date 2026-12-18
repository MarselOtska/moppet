# Hair goal ledger

Contract: `plan.md`. Phase A owner: Claude, branch `claude-moppet`. One block per goal, newest state only;
history is in git. `PASS` needs evidence that exists on disk and is named under `artifacts`.

## Where things are

| Thing | Location |
|---|---|
| This checkout (git worktree, branch `claude-moppet`) | `C:\Users\Public\Documents\Github\model-workflow\claude-moppet` |
| Repository store (bare) | `C:\Users\Public\Documents\Github\model-workflow\moppet.git` — branch `main` = as-found source snapshot `f8b84fc` |
| Live project folder (not a git checkout; other agents write to it) | `C:\Users\Public\Documents\Github\model-workflow\moppet` — read-only for this branch |
| Python | `C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe`, always with `PYTHONPATH=<this checkout>\src` (the venv's editable install points at the live folder) |
| Frozen inputs (git-ignored, hashed) | `out\…` and `out\_external\…` in this checkout; manifest `benchmarks/hair/manifests/dev_baseline_freeze.json` |
| Stored outputs of the original runs (git-ignored, hashed) | `benchmarks/hair/data/stored_baseline/<run>/` |
| Benchmark runs | `benchmarks/hair/runs/<run-id>/<case or run>/` |

Commands: `HAIR_AGENT_HANDOFF.md` and `python -m moppet.hairbench --help`.

## Rulings

Decisions taken where the contract or the checkout left a gap. Each: what, why, cost if wrong.

- **R1 — repository layout.** `moppet/` was not a git repository and Codex was running this same contract
  inside it. I created a bare repository beside it (`moppet.git`), imported a source-only snapshot read-only
  as `main`, and added the `claude-moppet` worktree. Nothing was written into `moppet/`. *Why:* a `.git`
  appearing inside a folder another agent is working in changes that agent's environment and makes
  `git clean` possible next to 96 GB of untracked outputs. *Cost if wrong:* the owner wanted `moppet/` itself
  to be the main checkout; that is one `git init` + `fetch` + mixed `reset` there.
- **R2 — snapshot contents.** The snapshot is "source as found at 09:58 on 2026-12-11". It includes edits other
  sessions were making that morning (`src/moppet/aaa2027/`, `blender/generate_cc0_cohort.py`,
  `web/moppet-materials-webgpu.js`, a 09:25 edit to `hair_engine_v3.py`) and excludes Codex's `benchmarks/`
  folder so that this branch's baseline is an independent measurement. *Cost if wrong:* a later merge has to
  reconcile two `benchmarks/hair/` trees.
- **R3 — ledger.** The contract's ledger and handoff files are the record; the generic plan-execution
  workspace, per-task briefs and task scripts are not used because the contract defines goals, gates and a
  ledger of its own. *Cost if wrong:* none functional.
- **R4 — shared environment.** The live folder's virtual environment is used read-only; nothing is installed
  into it. *Cost if wrong:* a needed package is missing and has to be vendored or installed elsewhere.
- **R5 — replay method.** Legacy driver scripts are copied into this checkout with only their path prefixes
  rewritten (live folder → this checkout; ComfyUI input folder and another tool's private folder →
  `out/_external/`). They run unmodified otherwise. *Why:* they hard-code the live output folder and would
  overwrite the stored baselines. *Cost if wrong:* a path that should have been rewritten was missed; the
  freeze lists every remaining absolute path (only the Blender install path remains).
- **R6 — third-party web page.** `cbarbaby_brief.md` and `cbarbaby_brief_files/` (a saved web page) were
  removed from the branch tip and ignored. They remain in the as-found baseline commit of this local
  repository. *Cost if wrong:* restore with `git checkout f8b84fc -- cbarbaby_brief.md cbarbaby_brief_files`.
- **R7 — contract wording.** `plan.md` names Codex as the Phase A agent in several places and Claude in the
  sequencing list; this branch reads "Codex" in Phase A sections as "the Phase A agent".
- **R8 — /goal 00 status with full re-fits outstanding.** The gate asks for one reproducible run per active
  backend on both characters. That is met by re-rendering the stored state through all three backends
  (exact on five of six, and the sixth explained). The full re-fits of the saved scripts were stopped twice
  by GPU contention from two other agents and are listed as open items. I marked the goal `PASS` on the
  gate and kept working on goals that tune nothing against unreproduced numbers. *Cost if wrong:* a reviewer
  who reads the goal's bullets as part of the gate will call it `PARTIAL`; the open items say exactly what is
  missing and the command that closes each.
- **R9 — GPU etiquette on a shared card.** One GPU job at a time from this branch, and none that needs more
  than about 6 GB while other agents hold more than 14 GB. Long 125,000-strand fits wait for a quiet card.
  *Cost if wrong:* slower progress on this branch.
- **R10 — colour reference for Vela iter5 Cycles.** Because today's render script cannot reproduce the stored
  colour, the Cycles reference for Vela iter5 is the re-render `runs/baseline-00-rerender/vela_iter5`, not the
  stored report. *Cost if wrong:* comparisons against the stored colour numbers are off by up to 3.7 ΔE
  (palette metric).

- **R11 — one fix pass after the whole-branch review.** A fresh-context reviewer read the branch at
  `7b04543`/`d4c5054` and returned no Critical, nine Important and seven Minor findings. All nine Important
  findings were fixed in one pass, each behind a test that failed first (section "Final review" below). The
  wrong or over-stated sentences the reviewer listed under Minor finding 16 were corrected too, because a
  wrong sentence in a report costs a reader more than it costs to fix. The other minors are deferred and
  listed. No second review was requested. *Cost if wrong:* a fix that the tests do not cover is unreviewed.
- **R12 — the evaluation coverage stays `coverage-v0`, clamps included.** The review showed the Gaussian
  renderer clamps what it draws (60 µm width floor, 12 mm splat length, 36 px tile radius). The physical
  coverage and the parity ladder now draw without them; the default evaluation coverage keeps them, because
  it stands for what the Gaussian tracks draw and every stored run was scored with it. Measured cost: the
  clamps change 1–5 % of the hair area and move hair IoU against the reference by −0.021 to +0.009
  depending on the view. *Cost if wrong:* two reconstructions that differ by less than about 0.02 may rank
  differently under an unclamped coverage; such differences are re-checked with it before being called a
  result.
- **R13 — metric specification version 2 mid-contract.** Outline metrics (silhouette distance, boundary F)
  now fill enclosed holes first. Mask ratios are unchanged, so every hair IoU and bleed number stays
  comparable; outline numbers of version 1 are kept in their files and not re-labelled; the baseline
  report's outline columns were re-scored. *Cost if wrong:* a reader compares a version 1 outline number
  with a version 2 one; `metrics.json` of version 2 carries `metric_spec_version`.
- **R14 — how a candidate is judged against run-to-run spread.** A view counts as better or worse only if
  every repeat of the candidate beats every repeat of the baseline (three repeats each, same commit,
  `hairbench compare`). A criterion written before the run as "more than 0.015" is applied to the
  difference of the means and additionally requires the ranges not to overlap. *Cost if wrong:* with three
  repeats a real but small effect is reported as "overlapping". The other direction exists too: with no
  effect at all, two sets of three separate by chance with probability 1 in 10 per comparison, so about
  one or two of the fifteen view-and-metric flags of a case can be chance. A flag is read together with its
  size against the measured spread, never alone.
- **R15 — the ear-label correction is not one of the three hypotheses of /goal 03.** Vela's scalp file marks
  30 of the base topology's 2,532 ear vertices, so 260 of her scalp faces lie on ear vertices and hair is
  rooted there. Applying the topology's label (`ear_mask_source=base_topology`) is a correction of an input
  defect measured in /goal 02; it is judged on root validity and on not regressing, not on improving IoU.
  The label file is `assets/scalp/canonical_scalp_female_v2.npz`, which every head on this topology
  shares; the engine's geometric ear detection finds 32 (Vela) and 0 (Rex) vertices and is not usable.
  *Cost if wrong:* a fourth hypothesis was run on this goal without being counted.
- **R16 — repeats are run from a committed tree.** `hairbench reconstruct --require-clean` refuses to run
  when `src/` or `blender/` differ from the commit. Every run whose numbers are compared with another run's
  was made with it from `d7d6130` on (run ids `clean-*`). Earlier repeats (`general-g0-full-r3/r4`,
  `general-g2drop-full-r2/r3`, and the H3 runs at 16 and 38 px) ran while I was editing the working tree;
  their `environment.json` records the differing source digests, and they are not used for any verdict.
  *Cost if wrong:* none; the cost of the earlier practice is under "Slips".

## Budgets and seeds

- Default per goal: three distinct hypotheses, at most 3 wall-clock GPU hours of experiments, then `PARTIAL`
  or `BLOCKED` with the strongest result.
- Seeds: legacy replays keep the scripts' seed 2026. New experiments run seeds 2026, 7 and 42 wherever a
  result depends on a random draw and the run is affordable.
- Measured spread. Renderers re-render stored state to within 0.0005 levels (none bit-identical). General
  pipeline G0, three repeats at one commit with seed 2026 (the seed fixes CPU draws; the GPU optimisation
  is not deterministic): per-view hair IoU range 0.0018–0.0047 (Rex), 0.0018–0.0159 (Vela, largest on her
  45-degree view); false hair on skin up to 0.0042 / 0.0198; hair outside the reference up to 0.0052 /
  0.0082 (`benchmarks/hair/protocol/spread_*_clean-g0.json`). A fourth identical-input run on Rex stayed
  within 0.005 on every view. Legacy full fits: fitted views 0.002–0.015, the unseen rear view up to 0.027
  (Vela) and 0.012 (Rex). A claimed improvement must exceed the spread of the pipeline it changes; with
  three repeats each, ranges also separate by chance (see R14).

## Goals

```yaml
goal: "00"
owner: claude
status: PASS            # on the gate; see open_items and ruling R8
depends_on: []
baseline_commit: f8b84fc
candidate_commit: null
hypotheses:
  - "Stored Track 1 numbers are reproducible from stored renders with the scripts' own metric code: confirmed, exact (2 runs x 5 views x 8 metrics)."
  - "Each backend turns the stored state into the stored image: confirmed for Rex on all three (exact) and for Vela on both Gaussian tracks (exact); Vela Cycles reproduces silhouette (0.003 IoU) but not colour (palette dE up to 3.7) because the render script was edited after that run."
  - "A full re-fit of each saved script reproduces the stored report: confirmed for Vela iter5 and Rex iter2 (two re-fits each: fitted views within 0.006 hair IoU of the stored means, the unseen rear view within the 0.027 spread between re-fits). NOT reproduced: Vela iter7 (re-fit 0.013 higher, half the skin bleed; engine edited after that run) and Rex v5 (silhouette matches, colour does not: its saved script renders near-white hair and beard)."
commands:
  - "hairbench freeze | verify | replay | rerender-stored [--cycles] | evaluate-renders | evaluate-strands | baseline-table"
  - "pytest tests/unit/test_hairbench_legacy_eval.py"
artifacts:
  - benchmarks/hair/manifests/dev_baseline_spec.json
  - benchmarks/hair/manifests/dev_baseline_freeze.json
  - benchmarks/hair/manifests/legacy_render_params.json
  - benchmarks/hair/baseline/REPORT.md
  - benchmarks/hair/baseline/manifest.json
  - benchmarks/hair/baseline/metrics.csv
  - benchmarks/hair/baseline/environment.json
  - benchmarks/hair/baseline/audit_findings.md
  - benchmarks/hair/baseline/audit/
  - benchmarks/hair/baseline/*_stored_cycles_mask_audit.jpg
  - benchmarks/hair/baseline/standard_eval/
  - benchmarks/hair/runs/baseline-00-rerender/
  - benchmarks/hair/runs/legacy-stored-coverage/
  - benchmarks/hair/runs/_aborted/
  - docs/hair_license_provenance.md
metric_changes: {}       # nothing was changed; standard-metric scores of the stored runs are in REPORT.md section 2
visual_findings:
  - "Vela: fluffy feathered mass instead of a sleek bob; no readable part; 28 % too large from the rear three-quarter view, covering ear and nape; pale pink cast."
  - "Rex: dark clumpy curly cap instead of salt-and-pepper spikes; smooth silhouette; blotchy rear colour; beard painted into the skin."
regression_checks:
  - "tests/unit at f8b84fc from this checkout: 168 passed, 8 skipped (4 missing local assets, 4 Rust symbols)."
license_checks:
  - "Open provenance issues P1-P8 in docs/hair_license_provenance.md; P1-P6 need an owner decision."
compute_spent: "about 25 GPU-minutes of my own jobs, most of it lost to contention"
blockers: []
open_items:
  - "Stage profile of reconstruction on an idle GPU (the re-fit timings in REPORT.md section 4 were taken while other jobs shared the card)."
  - "Neither capped legacy run (Vela iter7, Rex v5) was re-rendered from stored state."
next_action: null
reviewer: null
```

```yaml
goal: "01"
owner: claude
status: PASS            # every gate item has a test or a file below; see open_items
depends_on: ["00"]
baseline_commit: f8b84fc
candidate_commit: null
hypotheses:
  - "The rear-view bleed anomaly is a denominator artifact: REJECTED. It is real hair on skin (Vela 22,558 of 33,786 visible-skin pixels); the legacy headline simply left that view out."
  - "The development references are mutually consistent under the saved cameras: REJECTED for Vela (45-degree view: 17.2 % of its hair mask unexplained; rear three-quarter view: 10.6 % of visible skin outside the fitted head), holds for Rex (< 0.5 %)."
  - "The three projection implementations agree: the camera maths does (tests), but the rasteriser samples at integer coordinates, half a pixel late relative to cameras, Blender and the bare depth."
done:
  - "metric_spec.md v1, then v2 after review (outlines on hole-filled masks; interior hole share reported); metrics, colour (CIEDE2000 against 34 published pairs), evaluation and pooling with raw numerators and denominators; six seeded bugs caught by the fixtures"
  - "camera model with analytic projection, rescale, back-projection and Blender-mapping tests; scalp-UV and projection convention tests"
  - "rasteriser fixtures on the CUDA kernel and the reference: compositing, head occlusion, pixel convention"
  - "case manifests with fixed splits; fit refuses dev-validation views; sealed-set protocol; after review: every command loads cases through load_case (validates), scoring refuses other splits, a fit view left out of a run is scored as fit_left_out"
  - "reference-consistency checks, confidence masks, raw and weighted ratios side by side"
  - "standard evaluation commands, per-view CSV, comparison sheets"
  - "general reconstruction entry point and the view-subset protocol definition"
  - "view-subset protocol run on both cases (16 reconstructions): leave-one-view-out, no-frontal, 1 and 2 views"
  - "Blender render fixture: spheres land within 0.12 px of the camera model"
  - "depth-aware ear label from the base topology's ear set; visible-ear label in the cases"
gate_evidence:
  - "metric fixtures pass and equal hand counts: tests/unit/test_hairbench_{metrics,color,evaluate}.py"
  - "cameras reproduce synthetic projections: test_hairbench_camera.py, test_hairbench_blender_camera.py, test_hairbench_render_fixtures.py, test_hair_conventions.py"
  - "no leakage: cases.load_case / validate_case, runs.evaluate_strands, pipeline_v3.load_fit_inputs, evaluate.summarize_views and their tests"
  - "per-view bleed reconciles with the aggregate: every ratio stores numerator and denominator; pooled = sum/sum (runs/*/metrics.json)"
metric_changes:
  general_pipeline_G0_coverage_v0:
    rex_4v: {fit_mean_iou: 0.860, rear_three_quarter_iou: 0.757, leave_one_out_mean_iou: 0.675, leave_one_out_worst_iou: 0.445}
    vela_4v: {fit_mean_iou: 0.806, rear_three_quarter_iou: 0.779, leave_one_out_mean_iou: 0.583, leave_one_out_worst_iou: 0.473}
visual_findings:
  - "General pipeline, Rex: silhouette a few pixels too large all round, hairline too low in the middle and missing at the temples, large overshoot on the unobserved right-rear side."
  - "General pipeline, Vela: back view (a fitted view) 25 % of the predicted hair lies outside the reference; a stray strand loop in the rear three-quarter view; hair over the visible ear in profile."
artifacts:
  - benchmarks/hair/metric_spec.md
  - benchmarks/hair/manifests/cases/
  - benchmarks/hair/manifests/SEALED_SET_PROTOCOL.md
  - benchmarks/hair/baseline/reference_consistency.md
  - benchmarks/hair/baseline/reference_consistency/
  - benchmarks/hair/protocol/
  - benchmarks/hair/runs/general-g0-*/
  - benchmarks/hair/fixtures/
open_items:
  - "No reference beard masks exist: scalp-hair metrics exclude the beard by construction, a separate beard score needs labels (/goal 11)."
  - "Reference masks are used as stored; Rex's have rectangular cut artifacts and both sets had an ear veto applied by the legacy mask refinement (at most 0.3 % of hair pixels)."
  - "Vela's calibration is frozen as found although it is visibly off in three views; a corrected calibration would be a new case."
  - "Rex's rear three-quarter camera was fitted by the legacy preparation script to that image's skin landmarks and foreground outline (audit item 12, examined): no hair mask or groom enters it, but the landmark windows are constants written for that image."
blockers: []
next_action: null
reviewer: null
```

```yaml
goal: "02"
owner: claude
status: PASS            # on the gate's four items; see open_items
depends_on: ["01"]
baseline_commit: f8b84fc
candidate_commit: null
hypotheses:
  - "The Gaussian tracks draw the same strands larger than Cycles because of width definition, antialiasing and the engine's own clamps, not geometry: confirmed. Legacy width 0.896 / 0.927 IoU vs the Cycles mask (Rex / Vela); physical width + dilation compensation + 2x supersampling 0.953 / 0.970; without the engine's 60 um width floor, 12 mm splat-length cap and 36 px tile radius (found in review) 0.968 / 0.971, worst view 0.949 / 0.952; half-pixel offset worth about 0.002."
  - "The cylindrical and Bishop tracks rasterise the same strands alike: confirmed (less than 0.0002 IoU apart)."
  - "The hand-written CUDA gradients are correct: confirmed against the reference, which matches finite differences."
  - "Roots are on the scalp: confirmed by measurement (max 0.059 mm); but Vela has 917 strand roots on ear vertices."
done:
  - "parity ablation ladder (legacy width, physical sigma, compensation, supersampling, engine clamps removed, Cycles width profile, stored radius scale, half-pixel, Bishop) against the Cycles hair mask, both stored runs: benchmarks/hair/runs/parity-02b/"
  - "oracle scenes through Cycles curves and the calibrated Gaussian render: single fibre, crossed fibres, dense lock"
  - "gradient checks: finite differences in float64, CUDA vs reference on grazing, occlusion-boundary and depth-tie scenes"
  - "canonical groom file (lossless) and export loss report: .cbhair v2 moves roots by up to 0.49 mm"
  - "measured root report; ear roots counted against the base topology's ear set"
  - "scalp-cap share of the legacy Cycles masks: up to 6.1 % (Vela iter7), 1.5 % (Rex v5)"
artifacts:
  - benchmarks/hair/parity/README.md
  - benchmarks/hair/runs/parity-02/
  - benchmarks/hair/runs/parity-02b/
  - benchmarks/hair/runs/general-g0-full/root_report.json
  - benchmarks/hair/runs/general-g0-full/export_loss_report.json
  - benchmarks/hair/fixtures/
open_items:
  - "No synthetic groom with known ground truth yet (arrives with /goal 06)."
  - "No guide-only debug views."
  - "The contract's final cross-backend target (0.97) is met by the mean only when Rex's stored radius scale is applied (0.9698 / 0.9716) and by no frontal view (0.952 to 0.960). What is left is not separated: 4-sample Cycles masks, Cycles' smooth curve against 15 straight segments."
  - "The engine's Gaussian tracks (fit loop, Track 2/3 renders) still have the three clamps and no dilation compensation."
  - "Common material and lighting across tracks was not attempted (goals 09, 10, 12)."
  - "The engine's own fit loop still uses the uncorrected rasteriser (ballooned sub-pixel fibres, half-pixel offset)."
blockers: []
next_action: null
reviewer: null
```

```yaml
goal: "03"
owner: claude
status: PARTIAL         # three hypotheses spent, gate not met; goals 04-12 not started (contract: stop dependent work)
depends_on: ["02"]
baseline_commit: f8b84fc
candidate_commit: null   # nothing was made default; every option below is off unless set
hypotheses:
  - id: H1
    statement: "The voxel grid is not cubic (2.99 / 3.23 / 3.35 mm) but one mean spacing is used for the body and hair distance fields and for the style analysis; using the true per-axis spacing (flag voxel_spacing=per_axis) improves unseen-view geometry."
    criteria_set_before_running: "Run `hairbench protocol` on both cases. KEEP as default only if the mean leave-one-view-out hair IoU rises by more than 0.015 on at least one case and falls by more than 0.015 on neither, with no fitted view losing more than 0.015. Otherwise the flag stays non-default and the result is recorded. Spread reference: a repeat of general-g0-full on both cases."
    runs: "general-g0-full-repeat (spread), general-g1vox-* (candidate)"
    result: "NOT KEPT as default (criterion not met). Mean leave-one-view-out hair IoU: Rex 0.675 -> 0.678 (+0.004), Vela 0.583 -> 0.587 (+0.005); threshold was +0.015. Mixed per view: Vela front +0.020 and profile +0.030 when fitted, but her unseen rear three-quarter view -0.019 and its false hair on skin 70 % -> 73 %; Rex two-view budget unseen -0.036. Spread measured by the repeat: Rex <= 0.003 per view, Vela <= 0.017 (profile). The flag `voxel_spacing=per_axis` stays available and off; the distance thresholds in the volume builder were chosen under the old spacing, so the correction alone does not help."
  - id: H2
    statement: "Hair pixels of a fit view that no 3D shape consistent with the other fit views can produce (leave-one-out hull among the fit views only) pull the reconstruction toward an impossible compromise; ignoring them in the fit (flag drop_unexplained_hair=true) improves the other views. Prior evidence: leaving Vela's 45-degree view out raised her back view from 0.751 to 0.881."
    criteria_set_before_running: "Full four-view fit on both cases. KEEP as default only if, on Vela, the mean hair IoU over the fitted views other than the one that loses pixels rises by more than 0.015 and the rear three-quarter view does not fall by more than 0.015, and Rex (consistent views, nothing to drop) changes by less than 0.015 on every view. The view that loses pixels is judged on its confidence-weighted IoU."
    runs: "clean-g0-r1..r3 against clean-g2drop-r1..r3, both cases, commit d7d6130 (R16); compare_*_clean_g0_vs_g2drop.json. The earlier general-g2drop-full* runs are superseded."
    result: "NOT KEPT: criterion missed narrowly, threshold not lowered. Vela: the 45-degree view loses 13.4 % of its hair pixels. Mean hair IoU over front, profile and back 0.822 -> 0.837 (+0.0144 against > 0.015 required; the repeat ranges separate). Front +0.019 and back +0.020 (ranges separate), profile +0.004 (overlapping). 45-degree view raw -0.047, confidence-weighted -0.002 (overlapping). Rear three-quarter view -0.007 (overlapping, inside the allowance), but its false hair on visible skin rises 70.3 % -> 72.2 % (ranges separate). Rex: 0.14 % of one view's pixels dropped, every view within 0.003 (overlapping). Synthetic cases (one run each): no difference larger than the identical-input repeat below. The option stays available and off."
  - id: H3
    statement: "The hull's slack around each silhouette (`far_air_dilate_px`, 26 px in G0, 38 px in the legacy Vela script) is what lets hair spill outside the reference in directions no view constrains; a smaller slack reduces overshoot in unseen views without starving fitted views."
    criteria_set_before_running: "Full four-view fits at 0, 8, 16 and 38 px against G0 (26 px) on both cases. A value is a candidate only if predicted hair outside the reference in the rear three-quarter view drops by more than 3 percentage points on both cases while no fitted view loses more than 0.015 hair IoU; a candidate is then run through the whole protocol before anything is kept."
    runs: "general-g4air{0,8,16,38}-full (single runs; 16 and 38 px on Vela ran on an edited tree, R16), clean-g4air8-r1 and volume-g4air8 on the synthetic cases"
    result: "NOT KEPT: no value met the criterion. Rear three-quarter hair outside the reference, G0 22.2 % (Rex) / 21.0 % (Vela): 0 px 20.8 / 21.2; 8 px 21.0 / 20.3; 16 px 21.1 / 21.8; 38 px 22.3 / 22.2. Best drop 1.4 points (Rex) and 0.7 points (Vela) against 3 required; the measured spread of this metric is 0.5 / 0.8 points, so the verdict does not depend on the two edited-tree runs. On the synthetic cases 8 px shrinks the acceptance volume by 11 % (Rex 3,741 -> 3,336 cm3, Vela 6,147 -> 5,457 cm3) and its reach beyond the true hair by 3-4 mm per zone while losing almost no true hair (inside-hull share occiput 0.859 -> 0.852 Rex, 0.957 -> 0.952 Vela). The tighter volume does not carry through the reconstruction: unseen orbit views get worse (worst silhouette P95 Rex 31.2-31.7 -> 39.3 mm, Vela 15.3-16.3 -> 17.3 mm), fitted views slightly better (Rex 7.5-7.8 -> 7.1 mm, Vela 6.3-7.6 -> 5.3 mm); one run each, see the identical-input repeat below."
correction_outside_the_hypotheses:   # ruling R15
  ear_label: "ear_mask_source=base_topology. Vela (3 repeats, clean-g5ear-r1..r3): strand roots on topology ear vertices 917 -> 1; guide roots 74 -> 64, because the guide sampler puts 14 % of guides on the boundary vertices of all scalp faces, zero-weight ear faces included (canonical_scalp.py 796-821); one strand root is now 0.14 mm off the scalp (none was above 0.1 mm before). Hair over the visible ear in fitted views (px of the visible ear): front 1,377 -> 1,114 of 5,677; 45 degrees 421 -> 255 of 5,172; profile 1,083 -> 480 of 5,919; the rear three-quarter view's visible ear stays fully covered (1,810 of 1,810). Scores: front +0.023 (better), rear three-quarter -0.023 and its hair outside the reference +2.4 points (worse), back -0.005 (worse), false hair on skin in 45-degree and profile views -0.2 / -0.3 points (better). Not made default: it regresses the unseen view and leaves guide roots on the ear. Rex's scalp file already carries the full label, so his run had identical inputs (used below)."
  vertex_numbering_fix: "apply_ear_label first failed on Rex: his scalp file lists all 1,376 flagged vertices, four of which no scalp face uses. scalp_vertex_mesh_indices accepts either numbering only if it reproduces the mesh's scalp faces (90632b2, two tests). The failed attempt is recorded in runs/_aborted/clean-g5ear-r1_at_d7d6130/."
identical_input_repeat: "Rex with ear_mask_source=base_topology has the same inputs and configuration as G0, so clean-g5ear-r1 on rex_4v and synth_rex_g0 is a fourth repeat. Real case: every view within 0.005 of clean-g0-r1. Synthetic case: it falls outside the range of the three G0 repeats on 10 of 14 depth, silhouette and IoU summaries (for example worst unseen silhouette P95 34.8 mm against 31.2-31.7). That is expected: a fourth draw falls outside the range of three about half the time. Single-run synthetic differences in this goal are therefore not evidence of an effect."
volume_evidence: "hairbench volume-evidence (runs/volume-g0, runs/volume-g4air8): slices at crown, temple, occiput and nape heights plus the sagittal plane; per zone the hull's voxels, the share no fit view sees first, its reach from the head and, on synthetic cases, its agreement with the true hair. Real cases: 92 % (Rex) and 91 % (Vela) of hull voxels are never the first hull voxel a fit view meets; the hull reaches up to 154 mm (Rex crown) and 117 mm (Vela occiput) from the head."
gate_assessment:
  - "Synthetic visible depth improves over baseline: NOT MET (no candidate differs by more than the identical-input repeat)."
  - "Worst-view silhouette improves: NOT MET (H3 improves fitted views on the synthetic cases and worsens unseen ones)."
  - "No new scalp/ear clipping: met by every candidate as far as measured; the ear-label option removes 916 ear roots on Vela but is not default."
  - "Development held-out IoU improves, or a geometry benefit is shown without IoU regression: NOT MET."
strongest_result: "Where the acceptance volume is wrong, measured against known hair. On synth_rex_g0, 9.6 % of true hair voxels lie outside the volume. 3,507 of the 7,654 are inside the body-exclusion shell where roots start (expected). Of the 4,147 more than 3 mm from the head, 4,106 (99 %) are in the rear quadrant on the side no lateral camera sees, where the engine cuts the volume to the mirror image of the observed side plus 12 mm (hair_engine_v3.py 280-299). There 16.5 % of true hair is missing against 5.0 % elsewhere, and the reconstruction's surface sits 12.1-12.4 mm inside the true hair at the occiput, its largest zone error. On synth_vela_g0: 991 of 1,132 (88 %), 5.9 % against 4.9 %. File: runs/volume-g0/missing_true_hair.json."
root_cause_hypothesis: "In directions no view constrains, the volume is decided by hand rules, not evidence: the symmetry cut removes true hair (synthetic cases), and the reconstruction overshoots the reference in unseen real views (21-22 % of predicted hair outside it in the rear three-quarter view). None of H1-H3 touches those rules. Next hypothesis: replace the hard symmetry cut and the two-view air veto in unobserved regions with a soft confidence the fit can overrule only with evidence (the contract's 'soft confidence-weighted occupancy/SDF'). Limitation: both synthetic truths are G0's own grooms (in-distribution, they inherit G0's style); an independently authored synthetic groom (goal 06) is needed before this is trusted."
artifacts:
  - benchmarks/hair/protocol/spread_{rex_4v,vela_4v}_clean-g0.json
  - benchmarks/hair/protocol/compare_*_clean_g0_vs_*.json
  - benchmarks/hair/runs/clean-*/
  - benchmarks/hair/runs/volume-g0/
  - benchmarks/hair/runs/volume-g4air8/
  - benchmarks/hair/runs/clean-g5ear-r1/root_report.json
  - benchmarks/hair/manifests/cases/synth_{rex,vela}_g0.json
  - benchmarks/hair/runs/general-g1vox-*/, general-g2drop-full*/, general-g4air*-full/
compute_spent: "64 reconstructions, 1.24 GPU-hours of fitting, plus scoring, synthetic case builds and volume evidence; within the 3-hour budget"
blockers:
  - "Hypothesis budget spent (three) without passing the gate."
next_action: "Hand off /goal 03 as the first incomplete goal (HAIR_AGENT_HANDOFF.md). Start with the root-cause hypothesis above."
```

Goals 04–12: `TODO`, not started: /goal 03 is `PARTIAL` and the contract stops dependent work. Each depends on the previous one unless the contract says otherwise.

## Final review (whole branch, fresh-context reviewer, pinned at `7b04543`; fix pass ends at this commit)

Reviewer's result: no Critical, nine Important, seven Minor. Its goal verdicts: /goal 00 PASS on the gate
sentence, narrowly; /goal 01 PASS on the gate text, with findings 3, 4 and 5 as conditions before /goal 03
relies on it. Full suite after the pass: 390 passed, 10 skipped at `d7d6130` (skips: 4 missing local
assets, 4 unbuilt Rust symbols, 2 opt-in GPU tests).

- Final: fixed finding 1 (physical coverage did not draw the requested widths: 60 µm floor, 12 mm length
  cap, 36 px tile radius; parity causes confounded) — `test_physical_coverage_of_a_fibre_thinner_than_the_engines_width_floor_matches_its_physical_width`,
  `test_physical_coverage_of_a_fibre_with_long_segments_is_even_along_it_and_matches_its_physical_width`,
  `test_the_ladder_separates_the_engine_clamps_and_the_cycles_width_profile` RED→GREEN (before: 0.286 px
  drawn for 0.09 px requested), suite 372 passed / 10 skipped at `4af9b8e`. Parity table re-run
  (`runs/parity-02b/`), cause statements rewritten.
- Final: fixed finding 2 (run-to-run spread understated; `compare` judged single runs against a default
  band) — `test_spread_needs_at_least_three_runs_of_the_same_fit_views`,
  `test_repeats_are_compared_by_whether_their_ranges_separate`,
  `test_single_runs_are_compared_only_against_a_stated_or_measured_spread` RED→GREEN, suite 390 / 10 at
  `d7d6130`. Spread files from three clean repeats per case: `benchmarks/hair/protocol/spread_*.json`.
- Final: fixed finding 3 (protocol README quoted the outside-reference range as false hair on skin) —
  `test_the_unseen_view_sentence_names_each_metric_with_its_own_range` RED→GREEN, suite 390 / 10. The
  sentence is now generated from the run data.
- Final: fixed finding 4 (outline metrics counted pinholes as silhouette) —
  `test_a_pinhole_between_strands_does_not_move_the_outline_metrics`,
  `test_holes_in_the_reference_are_filled_too_and_a_gap_open_to_the_background_is_not_a_hole` RED→GREEN,
  suite 372 / 10. Metric specification version 2; the baseline table's outline columns re-scored.
- Final: fixed finding 5 (split guards not enforced where the documents said) —
  `test_a_case_with_a_view_outside_the_development_splits_is_refused_on_load_and_on_scoring`,
  `test_a_fit_view_left_out_of_a_run_is_scored_apart_from_the_development_validation_views`,
  `test_scoring_refuses_a_fit_view_the_case_does_not_allow_fitting` RED→GREEN, suite 372 / 10.
- Final: fixed finding 6 (replays did not record which code ran) —
  `test_the_code_state_names_the_commit_the_modified_source_files_and_a_hash_of_every_source_file`,
  `test_modified_tracked_source_is_refused_unless_explicitly_allowed`,
  `test_the_replay_status_records_the_code_it_ran_on_and_any_source_file_edited_while_it_ran`,
  `test_a_new_source_file_that_was_never_committed_is_refused_too` RED→GREEN, suite 390 / 10. The same
  guard now exists for reconstruction runs (`--require-clean`, ruling R16).
- Final: fixed finding 7 (replay timeout and failure handling) —
  `test_a_driver_that_goes_silent_is_stopped_at_the_timeout_together_with_the_processes_it_started`,
  `test_a_failing_driver_is_recorded_and_its_partial_outputs_are_kept_apart_from_complete_ones`,
  `test_a_failed_or_timed_out_replay_cannot_be_used_as_a_result` RED→GREEN, suite 372 / 10.
- Final: fixed finding 8 (mirror leak detection could be bypassed; a leak did not fail the freeze) —
  `test_a_path_that_climbs_out_of_the_mirror_with_dot_dot_is_reported`,
  `test_network_paths_are_reported_in_raw_and_escaped_spelling`,
  `test_a_driver_that_names_a_path_outside_the_mirror_fails_the_freeze`,
  `test_external_folders_are_created_only_from_code_and_only_inside_the_mirror`,
  `test_an_image_referenced_by_an_absolute_path_outside_the_mirror_is_found_and_a_relative_one_is_not`
  RED→GREEN, suite 372 / 10. The eight mirrored `.blend` files were listed once: 8 file references each,
  all packed, none outside the mirror (`baseline/blend_file_references.json`).
- Final: fixed finding 9 (the lower fitted score of the general pipeline was blamed on fitted opacity) —
  documentation only, so no test applies. Checked in both legacy drivers: both refine guide offsets
  against the fit views and store the refined strands. Ledger note, handoff and parity README reworded.
  Not done: scoring the pre-refinement strands, which would measure the size of the effect.
- Final: Ruling: reviewer's "not verified" item, audit item 12 (Rex's rear camera calibrated on the
  held-out image) — examined and recorded in `audit_findings.md` and under /goal 01's open items; the
  calibration uses skin landmarks and the foreground outline, no hair — cost if wrong: the rear view's
  hair score depends on a camera whose pose was anchored by hand to that image.
- Final: Ruling: reviewer's "not verified" item, the iter7 cause — the report now says the cause is not
  established and gives the reviewer's hull-voxel observation; no earlier engine copy exists to test —
  cost if wrong: none beyond the stated uncertainty.
- Final: Ruling: finding 16's wording and number corrections were made although graded Minor (R11) —
  cost if wrong: about ten sentences changed without a second review.
- Final: minor (deferred): finding 10 — NaN and missing data are dropped silently in aggregation (an empty
  prediction's boundary F is dropped from the mean; a fit view missing from the results is dropped).
- Final: minor (deferred): finding 11 — the leave-one-out hull is not a strict upper bound (voxel-centre
  carving with an 8–12 px footprint; "consistent" holds to about 4.5 mm); `drop_unexplained_hair` inherits
  this and always cuts the view with the larger silhouette.
- Final: minor (deferred): finding 12 — `pipeline_v3.py` configuration: the volume is built before the
  archetype is known; a missing `gender` silently becomes "female" (live for Vela); the one archetype
  branch carries the two development characters' settings; a crashed run folder counts as already run.
- Final: minor (deferred): finding 13 — `case-labels` hard-codes `canonical_scalp_female_v2.npz` and falls
  back to an empty ear set if it is missing. (The new `ear_mask_source=base_topology` path raises instead.)
- Final: minor (deferred): finding 14 — the `.cbhair` attribute-loss list is a constant, not a measurement.
- Final: minor (deferred): finding 15 — colour, PSNR, SSIM and GMSD are stored for flat coverage renders,
  where they mean nothing.
- Final: minor (deferred): finding 16, last item — `test_hairbench_legacy_eval.py` skips silently without
  the git-ignored mirror.

## Slips

- **Engine files edited during a replay** (found by the reviewer). `hair_engine_v3.py` and
  `canonical_scalp.py` were saved at 11:46:09 on 2026-12-10, inside the Vela iter7 replay window
  (11:41:09–11:46:30). The reviewer rebuilt the iter7 hull from the frozen inputs with the committed engine
  and got the replay's voxel count in both spacing modes, so the edit does not explain the iter7 mismatch;
  the replay is still not evidence of what the committed code does at every step. Replays now record the
  commit and a source digest before and after, and refuse modified source.
- **Source edited while a queue of repeats ran** (found by me, 2026-12-11, in the runs' `environment.json`).
  `general-g0-full-r3/r4`, `general-g2drop-full-r2/r3` and the H3 runs at 16 and 38 px ran with between two
  and five modified source files and five different source digests. None of the edits were meant to change
  the reconstruction (hairbench commands, the ear-label option, an extracted function), but that is a
  belief, not a record. All verdicts in /goal 03 below come from the `clean-*` runs made with
  `--require-clean` at one commit. The earlier runs are kept and labelled.
- **Tests written with the code, twice.** The zone and front-surface tests of `volume_evidence.py` were
  first run after the functions existed (their red state was an import error). Four bugs were then seeded
  by hand and five of the seven tests failed; the code was restored. A mutation check is weaker than a test
  seen failing for the right reason.

## Notes that outlive a goal

- **Shared GPU.** Three agents run this contract at once on the one RTX 4090 (Codex in `moppet/`, another
  agent in `agy-crybaby/`, this branch). When all three fit at once the card is overcommitted and jobs page
  into shared memory. Timings taken while other jobs run are not profiles.
- **Commit slip, corrected.** The repository's shared exclude list contained `/benchmarks/`; commits `cf25a63`
  to `90994a5` describe benchmark files they did not contain. `9cbfd0d` adds all of them; the exclude list is
  now empty.
- **Coverage renderer** (coverage-v0: fixed colour, opacity 0.90, legacy Track 2 width, half-pixel corrected,
  the engine's clamps included) scores the stored legacy strands close to the legacy Track 2 reports. It
  draws 1–5 % more area than the same widths without the clamps (ruling R12).
- **The legacy strands are refined against the views they are scored on.** The general pipeline's strands
  score lower on fitted views than the stored legacy strands under the same coverage render (Rex 0.860 vs
  0.932). The coverage render uses a fixed opacity, so fitted opacity cannot be the reason; both legacy
  drivers optimise guide offsets (`micro_g_delta`) against the fit views and save the refined strands (Rex
  driver lines 500–709, Vela iter5 driver 332–528). An earlier version of this note blamed fitted opacity.
- **Rex reference masks** have rectangular cut artifacts (straight nape cut, blocks at the collar, a wedge of
  shirt labelled skin in the rear views): boundary metrics for Rex are limited by mask quality.
