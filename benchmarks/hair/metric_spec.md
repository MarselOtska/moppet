# Hair benchmark — metric specification

Frozen in /goal 01. Code: `src/moppet/hairbench/{metrics,color,evaluate,cases}.py`. Fixtures:
`tests/unit/test_hairbench_{metrics,color,evaluate,cases}.py`. A definition changes only with a new section
in this file and a new `spec_version`; old numbers are never re-labelled.

`spec_version: 2` (version 1 → 2: section 5a; nothing else changed)

## 1. Inputs of one evaluated view

| Symbol | Meaning | Source |
|---|---|---|
| `A` | predicted hair coverage, float 0..1, at the evaluation resolution | renderer alpha (Gaussian tracks: `1 − T`; Cycles: hair object-index pass) |
| `I` | predicted image, 8-bit display-referred sRGB | renderer output |
| `H` | reference hair mask, float 0..1 | case manifest `hair_mask` |
| `S` | reference **visible non-hair skin**, float 0..1 | case manifest `skin_mask` (real references: segmentation of the reference image, so skin hidden by reference hair is not in it; synthetic cases: exact) |
| `E` | reference visible ear, float 0..1 (optional) | ear region of the bare head, visible in the reference |
| `F` | reference foreground (head + hair + body) | case manifest `foreground_mask`, else `max(H, S)` |
| `B` | bare-head foreground in the same camera, bool | bare depth < 8.5 m |
| `W` | confidence weight, float 0..1 (optional) | reference-consistency check, §6 |
| `mm/px` | millimetres per pixel at the head centre | `depth(head centre) / fx · 1000` |

All arrays are brought to the case's evaluation resolution before anything else: images and soft masks by
area resampling, depth by nearest neighbour. No crop is applied.

## 2. Binarisation

`P = A > τp`, `R = H > τr`, `Sv = S > τr`, strict inequality. **Standard thresholds: τp = τr = 0.5.**
The legacy scripts used τp = 0.35; legacy-compatible numbers must say so. Every evaluation also stores the
hair IoU for τp ∈ {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9} (the sensitivity curve) and the
threshold-free `soft_iou = Σ min(A, H) / Σ max(A, H)`.

## 3. Ratios (each stored as numerator, denominator, value)

| Name | Numerator | Denominator | Better |
|---|---|---|---|
| `hair_iou` | \|P ∧ R\| | \|P ∨ R\| | higher |
| `hair_precision` | \|P ∧ R\| | \|P\| | higher |
| `hair_recall` | \|P ∧ R\| | \|R\| | higher |
| `hair_outside_target` | \|P ∧ ¬R\| | \|P\| | lower |
| `skin_false_hair` | \|P ∧ Sv\| | \|Sv\| | lower |
| `ear_false_hair` | \|P ∧ E\| | \|E\| | lower |
| `fg_iou` | \|(B ∨ P) ∧ F\| | \|(B ∨ P) ∨ F\| | higher |
| `coverage_ratio` | \|P\| | \|R\| | closer to 1 |

`skin_false_hair` is the contract's "false hair on visible non-hair skin". Hair that covers an ear or the
nape in the reference is not in `S` or `E`, so it is never counted as a false positive. Body and background
are in no numerator of the hair metrics.

A ratio whose denominator is 0 has value NaN and is left out of every pool, with a count of how many views
were left out. With a weight `W`, every pixel count becomes `Σ W·[…]`; weighted results are stored under
`masks_weighted` **beside** the unweighted ones, never instead of them.

## 4. Pooling over views

Per split (`fit`, `dev_validation`), never across splits:

* `mean_of_views` — unweighted mean of the per-view values (each view counts once);
* `pooled` — `Σ numerators / Σ denominators` (each pixel counts once);
* `worst`, `worst_view`;
* `n_views`, `n_views_without_denominator`.

The two aggregates differ when views have very different denominators (a rear view shows little skin).
Gates quote the **per-view** values and the worst view; the pooled ratio is the check that per-view raw
counts reconcile with an aggregate. `gap = mean_of_views(hair_iou, fit) − mean_of_views(hair_iou, dev_validation)`.

## 5. Shape, colour and image metrics

* **Signed silhouette distance.** At every boundary pixel of `P` (a pixel of `P` with a 4-neighbour outside
  it; from version 2 on, of `P` with its enclosed holes filled, see 5a): `+d` to the nearest pixel of `R` when outside `R`, `−d` to the boundary of `R` when inside, 0 on it.
  Positive = the prediction overshoots. Stored: mean, median, median |d|, P95 |d|, max |d|, in pixels and in
  millimetres (× `mm/px`).
* **Boundary F-score.** Precision = share of `P`'s boundary pixels within `tol` px of `R`'s boundary; recall
  the converse; F = harmonic mean. Standard `tol = 2 px`; also stored for 1, 4 and 8 px.
* **Colour.** Per-pixel CIEDE2000 (kL = kC = kH = 1) between `I` and the reference on
  `erode(P ∧ R, 3 px)`: mean, median, P90, max and pixel count. Conversion: 8-bit sRGB → piecewise
  IEC 61966-2-1 → linear → XYZ (sRGB primaries, D65) → L\*a\*b\* (D65 white 0.95047, 1, 1.08883). Both images
  must be display-referred sRGB; a renderer that writes another view transform (Cycles AgX) is compared as
  written and the transform is named in the run's `config.json`.
* **PSNR, SSIM, GMSD** on `P ∧ R`, and PSNR/SSIM on the band within 4 px of `R`'s boundary. SSIM: luma,
  11-tap Gaussian window, σ 1.5. GMSD (Xue et al. 2014) is the perceptual metric: formula only, no learned
  weights, lower is better. None of these gates geometry.
* **Depth** (synthetic cases): |predicted − true| visible hair depth in mm on `P ∧ R`: median, P95, mean signed.
* **Tangent** (where a reliable reference direction exists): unsigned angle between projected predicted and
  reference 2D directions, 0..90°: median, P90.

### 5a. Version 2: outlines are taken on hole-filled masks

Version 1 took "boundary pixels" on the raw masks. A strand-level render is full of pinholes (background
showing between strands inside the hair), and the edge of every pinhole counted as silhouette: it added
boundary pixels far from the reference outline to the distance statistics and to the precision of the
boundary F-score.

From version 2, the signed silhouette distance and the boundary F-score first fill the enclosed holes of
both `P` and `R` (`scipy.ndimage.binary_fill_holes`: background not connected to the image border through
4-neighbours). A gap that is open to the background (a parting that reaches the hairline, space between two
locks) is not a hole and still counts. What the filling removes is reported separately per view as
`holes.pred` and `holes.ref`: enclosed hole pixels over the pixels inside the outline.

Mask ratios (hair IoU, false hair on skin, hair outside the target, ...), colour and image metrics are
unchanged, so they are comparable across versions 1 and 2. Silhouette distance and boundary F of version 1
(every `metrics.json` without `metric_spec_version`, and every column of them in a table dated before
2026-12-11) are not comparable with version 2 and are not re-labelled. Fixture:
`test_a_pinhole_between_strands_does_not_move_the_outline_metrics`.

## 6. Splits and confidence

* A view is `fit` or `dev_validation` in the case manifest; evaluation refuses a view in both. No Phase A
  manifest may contain a sealed view.
* The rear three-quarter views of Vela and Rex were shown in earlier proof sheets and were used while the
  legacy scripts were iterated: they are development-validation data, not an untouched test.
* Confidence weights come only from properties of the reference and the calibration (never from the
  prediction): see `benchmarks/hair/baseline/reference_consistency.md`.

## 7. What is not measured by these metrics

Hidden strands, root placement under the hair surface, strand-level realism and material response under
other lights are not identifiable from a silhouette and a colour difference against one reference image.
They are covered by geometry validators (roots, penetration, lengths), synthetic ground truth, relighting
tests and the visual rubric in `plan.md` §2.
