# /goal 00 — baseline report

Machine: Ryzen 9 7950X3D, 63 GB RAM, RTX 4090 24 GB (driver 621.47), Windows 11, Python 3.12.13,
torch 2.11.0+cu128, Blender 5.3.0 (`environment.json`). Source: as-found snapshot `f8b84fc`; inputs and
stored outputs frozen and hashed (`../manifests/dev_baseline_freeze.json`, 690 files, last verified clean
after all re-renders). Machine-readable results: `metrics.csv`, `manifest.json`.

The GPU was shared with two other agents running this same contract for the whole session; see
"What could not be done".

## 1. Are the stored numbers reproducible?

Three checks of increasing reach. "Legacy metric" means each script's own metric function with its own
thresholds (prediction > 0.35), so numbers are comparable digit for digit with the stored reports.

| Check | Vela iter5 | Rex iter2 |
|---|---|---|
| **A. Metric code on stored Cycles images** (no rendering) | all 40 values equal the stored report | all 40 values equal |
| **B. Stored strands and fitted state re-rendered, cylindrical Gaussian track** | images differ by 0.003 levels (8-bit, mean); all 40 values equal | images differ by 0.0002–0.0004 levels (mean; no pixel by more than 2 levels); hair IoU equal, skin bleed within 0.001 pt |
| **B. …Bishop track** (64,000 strands) | 0.003 levels; hair IoU within 0.0001 | 0.0003–0.0005 levels; within 0.001 pt |
| **B. …Cycles, stored config** | silhouette reproduced (mask IoU ≥ 0.992 vs stored, hair IoU within 0.003) but **colour is not**: mean 1.1–4.1 levels per view, palette ΔE changes by up to 3.7 (front 2.92 → 5.20, back 8.82 → 5.11), PSNR(hair) by up to 1.5 dB | **reproduced**: images differ by less than 0.0001 levels (mean; no pixel by more than 2 levels), every reported value equal |
| **C. Full re-fit from the saved script** (today's engine, one run each; `replays/*.json`) | completed in 355 s: fitted-view hair IoU within **0.001** of the stored report on all three tracks; rear three-quarter view **0.013–0.015 lower**; skin bleed within 0.12 pt on fitted views; Cycles palette ΔE 4.45 → 3.78 (render-script drift, see B) | completed in 212 s: fitted-view hair IoU within 0.0002 (Gaussian), 0.0015 (Bishop), 0.006 (Cycles); rear three-quarter view 0.002–0.008 higher |

Reading:

* The three renderers repeat for a fixed input to well under one 8-bit level: Rex's Cycles image comes back
  within 0.0001 levels (mean), and both Gaussian tracks reproduce stored images to a few thousandths of a
  level. None of the three is bit-identical.
* Vela's stored Cycles colour is **not reproducible with today's code**: `blender/render_studio_hair_cycles.py`
  was edited at 01:23 on 2026-12-11, after Vela iter5 was rendered (2026-12-10 20:03) and after Rex iter2
  (01:05), and the stored config does not pin what changed. Geometry numbers are unaffected. From here on
  the Cycles reference for Vela iter5 is the re-render in `runs/baseline-00-rerender/`, not the stored
  report.
* **Spread of a whole legacy fit** (same script, same inputs, today's engine, two runs each; `replays/`):
  fitted views agree to 0.002–0.015 hair IoU, but the unseen rear three-quarter view differs by **0.027**
  between the two Vela iter5 runs (0.754 and 0.781 on Cycles; the stored 0.767 lies between) and by
  0.008–0.012 between the two Rex iter2 runs. On a single unseen view, a difference between two legacy
  fits below about 0.03 is noise. The general pipeline's spread is measured separately, per case, from
  repeats of the same configuration (`../protocol/spread_*.json`): it is small for Rex and several times
  larger for Vela.
* **Vela iter7 (six views, all fitted) does not reproduce.** Its full re-fit on today's engine
  (`replays/vela_iter7_gpt26_baseline-00-r1.json`, 321 s) scores 0.012–0.013 higher mean hair IoU on all
  three tracks and half the skin bleed (about 1.5 % against 3.0 %); the front view moves from 0.669 to
  0.732. The cause was not established. `hair_engine_v3.py` was edited at 09:25 on 2026-12-11, minutes after
  that run's outputs were written, and no earlier copy of the file exists to test against; that edit is the
  likely cause, not a demonstrated one. A second observation points the same way: the hull the stored run
  reports has 87,564 voxels, and today's engine builds 95,361 from the same inputs (reviewer's rebuild at
  commit `7b04543`).
* **Rex v5 (beard) cannot be reproduced from its saved script.** The re-fit
  (`replays/thorbo_v5_hair_beard_baseline-00-r1.json`, 214 s) matches the stored silhouette (hair IoU within
  0.002 on fitted views, 0.006 on the rear view) but renders near-white hair and a white beard
  (`thorbo_v5_stored_vs_refit_cycles.jpg`; palette ΔE 12.3 → 25.2). The stored result used per-view hair
  light gains (front 2.2, side 0.28, back 0.21, top 0.7), a colour scale of (0.12, 0.05, 0.05) and a
  42,000-strand beard; the saved script produces no light gains, a colour scale of (0.45, 0.45, 0.45) and
  a 52,000-strand beard. The steps that turned one into the other were not saved.
* Neither capped run (iter7, v5) was re-rendered from stored state; their Cycles hair masks include the
  scalp cap (`../parity/README.md` section 5).

## 2. What the stored runs score under the standard metrics

Standard thresholds 0.5 / 0.5, definitions in `../metric_spec.md`, **version 2**. `fit` = the four views the
legacy fit used; `dev-val` = the rear three-quarter view. Sources: `standard_eval_v2/` and
`../runs/legacy-stored-coverage-v2/`.

The two outline columns (boundary F, silhouette distance) were re-scored on 2026-12-11 under version 2 of
the metric specification, which takes outlines on hole-filled masks; the version 1 values are in
`standard_eval/` and `../runs/legacy-stored-coverage/` and are not comparable. The change matters most for
Rex: his reference masks have enclosed holes covering up to 4.4 % of the area inside the outline (the
predictions 0.1–1.1 %), and under version 1 the edges of those holes were counted as silhouette (his Cycles
rear-view boundary F was 0.27 and is 0.16). All other columns are unchanged.

| Render | Split | Hair IoU (worst view) | False hair on visible skin, per-view worst | Outside target | Boundary F @2 px | \|silhouette\| median / P95 | ΔE00 median / P90 |
|---|---|---|---|---|---|---|---|
| Vela iter5, stored Cycles | fit | 0.835 (0.739) | 1.65 % | 6.8 % | 0.24 | 3.8 / 16.7 mm | 7.2 / 18.4 |
| | dev-val | 0.769 | **66.0 %** | 22.4 % | 0.07 | 17.6 / 36.6 mm | 7.2 / 17.1 |
| Vela iter5, stored strands, coverage render | fit | 0.880 (0.827) | 1.82 % | 8.3 % | 0.45 | 3.4 / 16.0 mm | — |
| | dev-val | 0.745 | **70.5 %** | 25.1 % | 0.05 | 16.2 / 39.3 mm | — |
| Rex iter2, stored Cycles | fit | 0.872 (0.810) | 0.40 % | 1.6 % | 0.43 | 1.3 / 6.4 mm | 7.3 / 14.7 |
| | dev-val | 0.808 | **9.3 %** | 13.0 % | 0.16 | 4.4 / 17.7 mm | 8.2 / 16.4 |
| Rex iter2, stored strands, coverage render | fit | 0.932 (0.899) | 0.98 % | 3.5 % | 0.77 | 0.6 / 3.9 mm | — |
| | dev-val | 0.777 | **14.3 %** | 19.3 % | 0.13 | 6.2 / 24.1 mm | — |

Against the contract's development checkpoints: hair IoU ≥ 0.85 on independent views — not met (0.745 to
0.808); observed/held-out gap ≤ 0.08 — met by Cycles (0.066, 0.063), not by the fitted strands under the
coverage render (0.135, 0.155); false hair on skin ≤ 1 % per view — not met on either rear view;
ΔE00 median ≤ 3 — not met (7.2 to 8.2; the stored "ΔE 3.8 to 4.5" and "0.6 to 0.8" are distances between
median colours, not per-pixel errors).

## 3. What the pictures show

`vela_iter5_stored_cycles_mask_audit.jpg`, `thorbo_iter2_stored_cycles_mask_audit.jpg`,
`../runs/legacy-stored-coverage/*/proof_sheet.jpg`.

* **Vela** (reference: sleek, straight, chin-length platinum bob with a side part). The reconstruction is a
  fluffy, feathered mass: strand directions are chaotic, there is no readable part, the blunt bottom edge
  is ragged, tips flip outward, and the colour is paler and pinker than the reference. From the rear
  three-quarter view it is about 28 % larger than the reference in area and covers the ear and the nape;
  from the back it overshoots both sides by 1.5–2 cm. In the 45° view a strip along the back of the hair
  is missing (the strip that conflicts with the other views, see `reference_consistency.md`). The hull's
  voxel staircase is visible on the silhouette.
* **Rex** (reference: short, spiky, salt-and-pepper brown hair). The reconstruction reads as a dark,
  clumpy, curly cap: individual spikes are absent, the silhouette is smooth where the reference is spiky,
  the colour is darker and more saturated with no grey mix, and rear views show blotchy colour noise. The
  beard is painted into the skin texture of the bald head.

Neither would pass the visual rubric's "convincing modern high-end groom" anchor in any category.

## 4. Cost

| Item | Time | Note |
|---|---|---|
| Vela iter5 full script (stored report) | 224 s | all three tracks, uncontended, by the original author |
| Vela iter5 full re-fit (mine) | 355 s, peak 6.7 GB allocated by PyTorch in the driver process (Blender's share and the CUDA context are not in this figure) | while my own protocol jobs shared the card: pre-sculpt 16 s, guide sculpt 56 s, expansion 9 s, Track 2 fit 112 s, `.ply` export 3.5 s, Cycles (3 calibration renders + final) 143 s, Track 3 + physics 13 s |
| Rex iter2 full re-fit (mine) | 212 s, peak 4.8 GB allocated by PyTorch (same caveat) | card mostly quiet |
| Rex iter2 / Vela iter7 / Rex v5 (stored reports) | 189 s / 283 s / 78 s | |
| Loading, volume, style, orientation field and guide tracing (my partial replays) | 16–17 s | mostly CPU |
| Guide sculpt, 380 iterations at 512 px (my partial replays) | 320–352 s | **contended**; not a profile |
| Expansion to 125,000 strands (my partial replays) | about 10 s | CPU |
| Re-render both Gaussian tracks, 5 views each | 8 s | forward only, includes loading |
| Cycles re-render, 5 views, 768 px, 64 samples, OptiX | 25 s (Rex) / 129 s (Vela, contended) | |
| Coverage render + standard evaluation, 5 views | 12 s | |
| Exporters on a general-pipeline groom (125,000 strands; `export_profile.json`) | canonical `groom.npz` save 1.2–1.3 s / load 0.11 s (24 MB); `.cbhair` v2 about 10 ms (0.11 MB); Unreal Alembic 0.26–0.32 s (60 MB) | CPU; the Alembic file was written, not imported into an engine |
| Peak GPU memory of the legacy Track 2 fit | about 8.1 GB dedicated | from the OS per-process counter during a replay |
| Stored asset sizes | `.ply` 127.5 MB, Unreal `.abc` 60.0 MB, `.cbhair` 0.12 MB, Cycles `.blend` 57.7–69.5 MB (four stored runs) | |

A stage profile of reconstruction on an idle GPU is still owed; the timings above marked contended must not
be used as a baseline.

## 5. What could not be done, and why

* **Full re-fits needed three attempts.** Two attempts on Vela iter5 were stopped after stalling: with three
  agents replaying the same fits the 24 GB card was overcommitted and jobs were paged to shared memory
  (75 fit iterations took over 16 minutes instead of about 25 seconds). Logs: `../runs/_aborted/`. On a
  quieter card all four scripts were re-fitted once (`../runs/baseline-00-r1/`, summaries in `replays/`).
  Vela iter5 and Rex iter2 were then re-fitted a second time (`../runs/baseline-00-r2/`).
* **One input is missing** for the six-view Vela set: `bare_03-06-left-profile-head_depth.npy` is named by
  `vela_gpt26_hair_refs/bare_inputs/_render_left_out.json` and does not exist in the live folder.
* **Exact code of the original runs** cannot be recovered (no version control before today).

## 6. Reproduce

```
PY=C:/Users/Public/Documents/Github/model-workflow/moppet/.venv/Scripts/python.exe   # run from the checkout root
PYTHONPATH=src $PY -m moppet.hairbench verify --manifest benchmarks/hair/manifests/dev_baseline_freeze.json
PYTHONPATH=src $PY -m pytest tests/unit/test_hairbench_legacy_eval.py -q                                  # check A
PYTHONPATH=src $PY -m moppet.hairbench rerender-stored --run vela_iter5 --run-id <new-id>               # check B, Gaussian tracks
PYTHONPATH=src $PY -m moppet.hairbench rerender-stored --run vela_iter5 --run-id <new-id> --cycles      # check B, Cycles
PYTHONPATH=src $PY -m moppet.hairbench evaluate-renders --case benchmarks/hair/manifests/cases/vela_4v.json \
    --renders-dir benchmarks/hair/data/stored_baseline/vela_iter5/02_track1_cycles --prefix track1_cycles_ --label cycles_stored --out <file.json>
PYTHONPATH=src $PY -m moppet.hairbench evaluate-strands --case benchmarks/hair/manifests/cases/vela_4v.json \
    --strands benchmarks/hair/data/stored_baseline/vela_iter5/02_track1_cycles/vela_iter5_track1_125k.npz --run-id <new-id>
PYTHONPATH=src $PY -m moppet.hairbench baseline-table
```

Findings on how the baselines were produced, what their metrics mean, and provenance: `audit_findings.md`,
`reference_consistency.md`, `../../../docs/hair_license_provenance.md`.
