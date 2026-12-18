# Reference-set consistency of the development cases

Computed from the references and the saved calibration only, never from a reconstruction
(`hairbench reference-consistency`, code in `src/moppet/hairbench/consistency.py`). Numbers:
`reference_consistency/<case>.json`. Pictures: `reference_consistency/*_unexplained_hair.jpg` and
`*_calibration_overlay.jpg` (white = outline of the fitted bare head, cyan = reference skin outside the
fitted head, yellow = fitted head outside the reference foreground).

## What is measured

| Quantity | Meaning | A consistent, well calibrated set gives |
|---|---|---|
| `hair unexplained` | share of a view's hair mask outside the projection of the visual hull carved from the **other** views' foregrounds | ~0 |
| `blame` | mean drop of the other views' unexplained share when this view is also left out | ~0 |
| `skin outside head` | reference visible skin outside the fitted bare head's silhouette | ~0 |
| `head outside reference` | fitted bare head outside the reference foreground (head + hair + body) | ~0 |

## Results

| Case | View (solved camera yaw) | Split | Hair unexplained | Blame | Skin outside head | Head outside reference |
|---|---|---|---|---|---|---|
| vela_4v | front (1°) | fit | 0.00 % | 0.001 | 2.56 % | 1.22 % |
| vela_4v | "45°" (−28°) | fit | **17.25 %** | 0.000 | 3.17 % | 4.74 % |
| vela_4v | "profile" (−69°) | fit | 0.00 % | 0.006 | 1.56 % | 1.06 % |
| vela_4v | rear three-quarter (−137°) | dev-validation | 0.00 % | 0.010 | **10.63 %** | 0.07 % |
| vela_4v | back (177°) | fit | 0.00 % | 0.043 | 1.27 % | 2.94 % |
| rex_4v | front (−1°) | fit | 0.14 % | 0.001 | 0.31 % | 0.00 % |
| rex_4v | "45°" (−23°) | fit | 0.00 % | 0.001 | 0.26 % | 0.00 % |
| rex_4v | "profile" (54°) | fit | 0.10 % | 0.001 | 0.66 % | 0.00 % |
| rex_4v | rear three-quarter (−123°) | dev-validation | 0.42 % | 0.000 | 1.64 % | 0.00 % |
| rex_4v | back (179°) | fit | 0.00 % | 0.001 | 0.92 % | 0.00 % |

Yaw 0° is a camera in front of the face; negative yaw is toward the character's right.

## Reading

* **Vela, "45°" view.** A strip along the back of the hair, 17 % of the hair mask, cannot be produced by any
  3D shape that also respects the other four silhouettes under the saved cameras; the conflict is with the
  back view (leaving the back view out as well removes it, hence that view's blame of 0.043). No geometry
  can score above 0.83 hair recall on this view without violating another view. The legacy reconstructions
  "miss" exactly this strip. Either this camera is wrong (it is solved at −28°, the picture looks closer to
  40°) or the generated pictures do not show one rigid hairstyle. The strip has confidence 0 in the case's
  confidence mask; evaluation reports raw and confidence-weighted ratios side by side.
* **Vela, rear three-quarter view.** 10.6 % of the reference's visible skin (cheek, ear, nape) lies outside
  the fitted head: the head is visibly mis-posed in this view. Skin-based numbers of this view measure the
  calibration as much as the hair, and are quoted with that caveat.
* **Vela in general** has outline offsets of several pixels on the face profile and neck in the 45°, profile
  and rear views. **Rex's five views fit their outlines closely** (≤ 1.6 %) and are mutually consistent.
  Hair accuracy measured on Vela is therefore bounded by calibration in a way Rex's is not.
* Rex's `head outside reference` is exactly 0 because Rex's foreground masks were built with the bare-head
  render as an input, so that column is not an independent check for Rex.
* The solved camera angles are far from the views' names (Vela "profile" −69°, Rex "profile" 54°). The names
  are labels of the generated pictures, not measurements.

## Consequences for the benchmark

* Cameras, head geometry and masks stay frozen for paired hair comparisons, as the contract requires. A
  corrected calibration, if made, is a new case with a new name, never an edit of `vela_4v`.
* Gates quote per-view raw values; the confidence-weighted value is shown next to it where a confidence
  mask exists. A view is never dropped silently.
