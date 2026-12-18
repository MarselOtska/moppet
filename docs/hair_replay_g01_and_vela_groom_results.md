# Moppet evaluation results and Vela groom revision

11 December 2026

All four hair reconstructions finished, but 55 of 260 measurements exceeded the archive tolerances. The AAA2027 G01 head-quality check also failed its published thresholds. Vela’s groom revision removed visible blue scalp from both measured crown patches and reduced hair extending below the reference nape by 70%. Back-view silhouette overlap improved on all three rendering tracks, with a small decrease in the six-view average.

## 1. Hair benchmark reproducibility

The archive comparison reran each reconstruction and compared its per-view scores with the historical run. The independent repeat comparison ran the fitting process a second time for Vela iteration 5 and Thorbo iteration 2. Each table entry counts individual metric comparisons that exceeded tolerance. A single view can contribute several measurements.

| Reconstruction | Outside tolerance vs. archive | Outside tolerance between independent fits |
| --- | ---: | ---: |
| Vela iteration 5 | 18 of 75 | 16 of 75 |
| Thorbo iteration 2 | 11 of 75 | 9 of 75 |
| Vela iteration 7, six generated reference views | 19 of 90 | — |
| Thorbo v5, hair and beard | 7 of 20 | — |
| **Total** | **55 of 260 (21.2%)** | **25 of 150 (16.7%)** |

The largest archive difference in hair silhouette intersection over union (IoU) was 0.0196, on Vela iteration 5’s 45° view in the cylindrical Gaussian renderer. The allowed difference was 0.005. When the fitted strands were held fixed and the archived Cycles settings restored, all five Vela iteration 5 views reproduced their archived hair IoU exactly. The Thorbo repeat stopped after 20 minutes on its first attempt and finished on retry. [Archive measurements](../benchmarks/hair/runs/baseline-00-full/archive_comparison.csv) · [Independent repeat measurements](../benchmarks/hair/runs/baseline-00-repeat-recovery/repeatability.csv) · [Benchmark method](../benchmarks/hair/baseline/README.md)

## 2. AAA2027 G01 head-quality evaluation

**G01 failed.** The earlier G01 report marked the stage as passed after evaluating six synthetic development identities. The follow-up reran landmark detection on all 20 frozen development identities and checked the seven available identity scores against the published minimum. [Earlier G01 report](../quality/aaa2027/reports/G01/report.md) · [Evaluation thresholds](../quality/aaa2027/evaluation-profile.yaml)

| Check | Evidence | Result |
| --- | --- | --- |
| Calibrated landmark reprojection | Fresh detections on 20 development identities, with errors expressed as a percentage of eye distance | 19 of 20 passed. For `dev_016`, median error was **2.29%** against a 2% limit. Its 95th-percentile error was **6.86%** against a 5% limit. |
| Cross-view identity consistency | Recorded DINOv2 scores for six development identities and one Rex reference pack | 2 of 7 reached **0.80**. The passing scores were 0.8001 and 0.8168. The five remaining scores ranged from 0.7072 to 0.7528. |

For `dev_016`, the detector found landmarks in three of four input views and produced 163 reprojection observations. The identity result uses previously measured embeddings, so its coverage is limited to those seven packs. [Per-identity threshold check](../quality/aaa2027/reports/G01/threshold_check.json)

## 3. Vela crown and nape

Iteration 7b exposed blue scalp beside the part in two oblique Cycles views. The revised groom adds 18,855 short fibers that follow the scalp surface. In the same fixed image regions, blue pixels fell from **1,511 to zero at +90°** and from **1,100 to zero at +135°**.

An initial nape trim removed too much hair from the front and side curtains. The final edit used the calibrated back view to lift only the points extending below the lower hairline. It adjusted 303 of the original 125,000 strands and 48 guides, with zero measured movement at the original strand roots. In the back Cycles render, hair pixels below the reference hem fell from **2,575 to 774**. The remaining skin overlap was concentrated around the ears. [Geometry measurements](../out/hair_v3_engine/vela_iter7c_crown_nape/geometry.json) · [Back view against the reference](../out/hair_v3_engine/vela_iter7c_crown_nape/nape_comparison.png)

![Matched Cycles close-ups of Vela’s crown at +90° and +135° and the back nape. Iteration 7b is above the revised groom.](../out/hair_v3_engine/vela_iter7c_crown_nape/before_after.png)

| Renderer | Back-view hair IoU, 7b → revised | Six-view mean hair IoU, 7b → revised |
| --- | ---: | ---: |
| Cycles strands | 0.7993 → **0.8045** | 0.8585 → 0.8581 |
| Cylindrical Gaussians | 0.7852 → **0.7919** | 0.8909 → 0.8883 |
| Bishop-coupled Gaussians | 0.7877 → **0.7941** | 0.8899 → 0.8873 |

The six-view means summarize the fitted reference cameras. The two additional crown angles provide a separate visual check. [Per-view results and crown measurement regions](../out/hair_v3_engine/vela_iter7c_crown_nape/review.json)

Blender reopened the final scene and read back **143,855 render strands and 2,048 guides** from the Alembic export. All 10 targeted G01 and hair-engine regression tests passed. [Blender scene](../out/hair_v3_engine/vela_iter7c_crown_nape/vela_crown_nape.blend) · [Alembic groom](../out/hair_v3_engine/vela_iter7c_crown_nape/vela_crown_nape.abc) · [Export readback](../out/hair_v3_engine/vela_iter7c_crown_nape/alembic_readback.json)
