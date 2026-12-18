# /goal 02 — canonical representation and cross-backend parity

Question: when the same strands look different through Cycles, the cylindrical Gaussian track and the
Bishop track, is that geometry, the rasteriser, or the material? This file covers unlit geometry only;
material parity is /goal 09, /goal 10 and /goal 12 and was not touched.

Commands: `hairbench parity-ablation --run <stored run> --run-id <id>`; fixtures under `tests/unit/`
(`test_hairbench_render_fixtures.py`, `test_hairbench_oracle_parity.py`, `test_hairbench_blender_camera.py`,
`test_gaussian_raster_gradients.py`, `test_hair_root_report.py`, `test_hair_export_roundtrip.py`).
Results: `../runs/parity-02b/<run>/parity_ablation.json` (this table), `../runs/parity-02/<run>/cap_effect.json`.
`../runs/parity-02/<run>/parity_ablation.json` is the first version of the table, measured before the
engine's clamps were found (review finding 1); its "physical" row is the "engine clamps" row below.

## 1. Same strands, three backends

The stored legacy strands (125,000 × 16 points) through Gaussian coverage variants, compared with the
stored Cycles hair mask of those same strands (hair IoU, both thresholded at 0.5; mean over five views,
worst view in brackets). Each row changes one thing from the row above it.

| Gaussian coverage variant | Rex iter2 (Cycles radius 0.096 → 0.036 mm) | Vela iter5 (0.205 → 0.088 mm) | Silhouette offset vs Cycles |
|---|---|---|---|
| legacy width (sigma 0.40 → 0.17 mm), opacity 0.9 | 0.896 (0.859), area ×1.117 | 0.927 (0.865), area ×1.080 | +2.4 / +1.9 px |
| sigma from the Cycles radius | 0.906 (0.874), ×1.104 | 0.940 (0.883), ×1.064 | +2.1 / +1.25 px |
| + opacity compensation for the screen dilation | 0.949 (0.927), ×1.049 | 0.958 (0.912), ×1.031 | +1.0 / +0.4 px |
| + 2× supersampling | 0.953 (0.933), ×1.045 | 0.970 (0.945), ×1.008 | +1.0 / 0.0 px |
| + without the engine's three clamps (**physical coverage**) | **0.968 (0.949)**, ×1.002 | **0.971 (0.952)**, ×1.004 | 0.0 / 0.0 px |
| + the Cycles width profile (exponent 1.55, sampled at segment midpoints) | 0.968 (0.950), ×1.004 | 0.972 (0.952), ×1.005 | 0.0 / 0.0 px |
| + the run's stored per-point radius scale (Rex only: 0.21–1.55, median 1.09) | 0.970 (0.952), ×1.006 | not stored | 0.0 px |
| Cycles width profile, without the half-pixel correction | 0.966 (0.946) | 0.970 (0.948) | |
| Cycles width profile, through the Bishop track | 0.968 (0.950) | 0.972 (0.952) | |

The engine's three clamps, removed one kind at a time from the "2× supersampling" row:

| Removed | Rex iter2 | Vela iter5 |
|---|---|---|
| nothing (the "2× supersampling" row) | 0.953 (0.933), ×1.045, +1.0 px | 0.970 (0.945), ×1.008 |
| the 60 µm width floor only | 0.967 (0.949), ×1.008, 0.0 px | 0.970 (0.944), ×1.005 |
| the 12 mm splat-length cap and the 36 px tile radius only | 0.962 (0.943), ×1.033, +0.6 px | 0.972 (0.952), ×1.006 |
| all three | 0.968 (0.949), ×1.002, 0.0 px | 0.971 (0.952), ×1.004 |

Causes, in order of size:

1. **Sub-pixel fibres are ballooned by the rasteriser's screen-space dilation** (0.22 px² added to every
   splat with no opacity correction): 0.02–0.04 IoU. A 0.1 mm-radius fibre at 0.6 m covers more than twice
   its physical width. Fix: scale opacity by `sqrt(det(cov) / det(cov + eps I))`.
2. **The engine clamps what it draws** (`strands_to_cylindrical_gaussians`, `project_cylindrical_gaussians`):
   up to 0.015 IoU (Rex) and 0.007 in Vela's worst view.
   * A splat is never narrower than sigma 60 µm. The sigma of a fibre of radius 0.096 → 0.036 mm is
     53 → 20 µm, so every Rex splat was drawn up to three times too wide. This was the unexplained
     "+1 px, area ×1.05" of the first version of this file.
   * A splat is never longer than 12 mm (sigma) and its tile radius never above 36 px. A segment longer
     than about 17 px on screen is cut off before its neighbour takes over, and the strand is drawn with
     gaps. In the general-pipeline grooms 2–3 % of Rex's splats and 62–75 % of Vela's need a larger radius
     at 1× (14–17 % and 88–92 % at 2×). The benchmark's physical coverage now subdivides strands on screen
     (`CoverageSettings.max_segment_px`) instead of raising the radius.
3. **Width means different things**: the Gaussian tracks' "radius" is a standard deviation 2–4 times the
   Cycles curve radius of the same run: about 0.01 IoU. Fix: `CoverageSettings.sigma_for_radius`.
4. **Dense locks still gain about half a pixel per side** after compensation, because each splat is blurred
   before the non-linear compositing: 0.003–0.012 IoU. Fix here: 2× supersampling.
5. **Per-point radius scale** (Rex's script turns fitted opacity and radius multipliers into a Cycles
   radius scale, which the Gaussian render did not apply): 0.002 IoU.
6. **Half-pixel convention**: the rasteriser samples at integer coordinates while cameras, Blender and the
   bare-head depth put pixel centres at +0.5: 0.002 IoU. Corrected in the benchmark renders; the engine's
   fit loop still has it.
7. **Width profile along the strand** (Gaussian tracks: exponent 1.35 sampled at `j / (n − 1)`; Cycles: 1.55
   per point): 0.0003 IoU. The two backends still disagree on it.
8. The cylindrical and Bishop tracks are the same rasteriser with a different covariance: they differ by
   less than 0.0001 IoU on these strands.

Contract checkpoint (cross-backend silhouette IoU ≥ 0.93, same geometry): met in every view of both
characters with physical coverage (worst view 0.949 Rex, 0.952 Vela; 0.933 and 0.945 before the clamps
were removed). Final target (≥ 0.97): met by the mean of both characters only when Rex's stored radius
scale is applied (0.9698 and 0.9716); not met per view (front views 0.952 and 0.953, 45° views 0.960 and
0.952). What is left has not been separated: the stored Cycles mask is a 4-sample estimate; Cycles draws a
smooth curve through the 16 points where the Gaussian tracks draw 15 straight segments; and neither has
been measured against a high-sample Cycles coverage of the same strands.

**The default evaluation coverage (`coverage-v0`) keeps the engine's clamps**, because it stands for what
the Gaussian tracks draw. On the general-pipeline grooms, drawing the same widths without the length cap
and tile truncation changes 1–5 % of the hair area (the unclamped strands end at their tips; the masks
agree at IoU 0.948–0.992) and moves hair IoU against the reference by −0.021 to +0.009 depending on the
view. Scores of two reconstructions are comparable only when both were rendered with the same coverage
settings; a difference smaller than about 0.02 should be re-checked with the unclamped coverage.

Both legacy scripts refine the guide geometry against the fit views (`micro_g_delta`, written out as the
final strands), and Rex's also fits per-segment opacity and radius multipliers; those fitted values reach
Cycles only as the radius scale above.

## 2. Oracles (Cycles curves vs calibrated Gaussian render, tiny scenes)

| Scene | Expected | Cycles | Gaussian (physical) |
|---|---|---|---|
| One straight fibre, radius 0.1 mm at 0.6 m (0.3 px wide) | covers 0.3 px per row | within 10 % | within 15 %, within 20 % of Cycles |
| Two crossed fibres 4 mm apart in depth | twice one fibre | within 12 % | within 20 % of Cycles |
| Dense lock: 120 fibres in a 3 mm band | opaque core, 4.8 px wide | core > 0.97 | core > 0.93, width within 20 % (23 % without supersampling) |

## 3. Cameras, pixels, gradients

* Benchmark camera vs engine projection: identical (test). Blender with the pipeline's own camera setup
  renders spheres within 0.12 px of the camera model's continuous coordinates, with an off-centre
  principal point and an oblique camera (rendered fixture).
* Rasteriser compositing and head occlusion match hand-computed values on both the CUDA kernel and the
  PyTorch reference; a rendered fibre is centred on its projection to 0.03 px with the half-pixel
  correction and is exactly half a pixel late without it.
* Gradients: the reference matches central finite differences in float64 (relative 2e-5) where the image
  is smooth; the hand-written CUDA backward pass matches the reference on a smooth scene, a grazing
  (15:1 elongated) splat and splats at the head-occlusion boundary (relative 2e-3). Two splats at exactly
  the same depth give identical coverage and a repeatable image.

## 4. Canonical asset

* `groom.npz` + `groom.json` (`src/moppet/hair/groom.py`) is the canonical form: guides, roots, normals,
  UVs, strands, guide bindings and layers, saved and loaded bit for bit; `validate_groom` reports NaNs,
  guides off their roots, out-of-range or unnormalised bindings and length mismatches.
* `.cbhair` v2 is a derived, lossy export: it moves guide controls and roots by up to **0.49 mm** (float16
  at head height, five times the 0.1 mm root tolerance) and drops strands, bindings and layers. The
  Gaussian `.ply` and the Unreal `.abc` have writers and no reader.
* Roots (`root_report`): every strand and guide root of the general-pipeline grooms and of the stored
  legacy strands lies on the scalp surface (max 0.059 mm; none beyond 0.1 mm). **Vela has 917 strand roots
  and 74 guide roots on ear vertices**; Rex 2 and 0. Vela's scalp file carries 30 ear vertices where the
  base topology's ear set has 2,532.
* A root is still only a position: triangle index and barycentric weights are discarded when roots are
  sampled, so nothing re-attaches a groom to a changed or deformed head (/goal 04).

## 5. Caps

The general pipeline renders no scalp cap. In the two legacy runs that used one, the cap shares the hair's
object index and is counted as hair by the Cycles mask pass. Rendering those configurations with and
without the cap: the cap alone accounts for up to **6.1 %** of the hair mask in Vela iter7 (front view;
3.6–5.4 % in other frontal views, about 0 % from behind) and up to 1.5 % in Rex v5. Hair IoU of those runs
is not comparable with uncapped runs.

## 6. Not done

* A synthetic groom with known ground truth as an oracle (comes with /goal 06).
* Guide-only debug views.
* A high-sample Cycles coverage reference, and a Gaussian render along the same smooth curve Cycles draws,
  to separate what is left of the gap (0.03 IoU in the frontal views).
* Removing the clamps from the engine's own tracks (they are still in the fit loop and in Track 2/3 renders).
* Moving the corrections (dilation compensation, half-pixel) into the engine's own fit loop: that changes
  reconstruction results and belongs with the geometry goals, behind an ablation.
