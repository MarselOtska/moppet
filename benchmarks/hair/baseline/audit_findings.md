# /goal 00 audit findings

Audit of the checkout at commit `f8b84fc` (source snapshot of the live `moppet/` folder, 2026-12-11) and of
the four legacy baseline runs frozen under `benchmarks/hair/data/stored_baseline/`.

Each finding says how it was established:

- **checked** — I read the cited lines or ran the cited command myself.
- **reported** — stated by a read-only audit subagent with file:line evidence, not re-checked by me. The two
  unedited subagent reports are in `audit/`.

Paths are relative to the checkout root. `V3` = `src/moppet/hair/hair_engine_v3.py`,
`RSH` = `blender/render_studio_hair_cycles.py`.

## A. How the baselines were actually produced

1. **There is no hair pipeline entry point in the source tree. Each baseline is a separate script under
   `out/`.** (checked) The four runs come from four scripts of 720–1,120 lines stored in the untracked output
   folder (`out/hair_v3_engine/vela/04b_…iter5….py`, `…/04e_…iter7….py`, `out/hair_v3_engine/thorbo/01_…py`,
   `…/01b_…v5….py`). `moppet build --to hair` runs the older hair-card stage, not this engine (reported,
   `src/moppet/pipeline.py:24,131`). The Track 2 per-Gaussian fit, the Track 1 colour calibration loop, the
   Track 3 render, the metric function and the proof sheet exist only in those scripts.
2. **The scripts carry per-character hand-set values.** (checked) Examples: `n_meso_clumps` 600 (Vela iter5),
   `720 if is_spiky else 600` (Rex iter2), 180 (Vela iter7), 220 (Rex v5); `fiber_var_strength`
   0.68 / 0.82 / 0.65 / 0.72; Cycles luminance exponent 0.84 / 0.92 / 0.88; a fixed
   `torso_yaw_deg = -58.0` for Rex's rear three-quarter view; separate loss weights and opacity floors per
   script. The contract forbids manually tuned per-character parameter sets, so the legacy numbers are a
   record of what was shown, not a baseline of a general pipeline. A single config-free entry point has to
   exist before later goals can be measured on "both characters, one code path".
3. **The code that produced Vela iter5 can no longer be recovered exactly.** (checked) The live folder was
   never under version control, and `V3` was modified at 09:25 on 2026-12-11, after iter5 (2026-12-10 20:02)
   and Rex iter2 (2026-12-11 01:04) were produced. A replay therefore measures "today's engine + the saved
   script", and any difference from the stored report mixes code drift with run-to-run variation. Two
   replays of the same run separate the two.
4. **The stored Track 1 numbers are exactly reproducible from the stored images.** (checked)
   `tests/unit/test_hairbench_legacy_eval.py` re-applies each script's own metric function to the stored
   Cycles PNGs and masks: all 5 views × 8 metrics equal the stored report for Vela iter5 and Rex iter2.
   Loading the masks with nearest instead of area resampling breaks the equality, so the check is not vacuous.

4a. **Two of the four stored results cannot be regenerated from what was saved.** (checked, by re-fitting)
   Vela iter7 re-fits 0.013 IoU higher with half the skin bleed (cause not established; the engine was edited
   minutes after that run, which is the likely cause). Rex v5 re-fits to near-white hair and beard: its stored look depended on light gains, a colour
   scale and a beard build that are not in its saved script. Details: `REPORT.md` section 1.

## B. What the reported metrics mean

5. **"Hair ΔE" is not a per-pixel colour error.** (checked, driver `_eval_view_metrics`) `hair_dE_palette` is
   the CIE76 distance between the *median* Lab colour of the predicted hair pixels and the median Lab colour
   of the reference hair pixels, on 8-bit sRGB through OpenCV. Two images with the same average hair colour
   and completely different structure score 0. The same reports also hold `hair_dE_pixel_med` (median
   per-pixel CIE76), which is 3–10 where the headline value is 0.4–0.8. The contract's colour target is
   per-pixel CIEDE2000 on an eroded common mask, a different and much stricter quantity.
6. **The reported "skin bleed" excludes the held-out view, and its denominator is the reference skin mask.**
   (checked) `skin_bleed = |pred_hair ∧ ref_skin| / |ref_skin|`, and the headline figure is the plain mean of
   the four fitted views. Vela's rear three-quarter view scores 66.8 % (Cycles), 71.6 % (Gaussian) and
   70.8 % (Bishop) and is simply not in the mean of 0.88 % / 1.19 % / 1.07 %. This is the "rear-view bleed
   anomaly" in the contract. Whether those 67–72 % are real hair-on-skin or a mislabelled or tiny skin mask
   in that view is a /goal 01 question; the per-view numerators and denominators are not stored.
7. **Thresholds are fixed and unreported:** predicted alpha > 0.35, reference hair mask > 0.50, skin mask
   > 0.50; masks are area-resampled to 768 px before thresholding. (checked)
8. **Track 2 and Track 3 are fitted to the reference pixels they are scored on.** (checked, iter5 driver
   lines 401–497) Per-segment colour, opacity, radius, per-strand roughness and guide offsets are optimised
   against the four fitted views' RGB and masks, then scored on the same four views. Their fitted-view IoU,
   ΔE and PSNR are training error. The held-out view is the only number with evidential weight, and it was
   visible to whoever iterated the scripts, so it is development-validation data.
9. **Track 2/3 predictions are composited over the bare-head render before scoring**, and their float alpha
   is not stored, so their IoU cannot be recomputed from the stored PNGs — only by re-rendering from the
   stored state. (checked)
10. **In two runs the Cycles "hair mask" includes a scalp cap.** (checked, RSH 235, 271–312, 563–591) The
    optional root cap mesh gets the same object index (5) as the hair, and the mask pass replaces every
    material with an emission of `object index == 5`, which discards the cap's own alpha fade. Wherever
    strands do not cover the scalp, the cap is counted as hair. Vela iter7 and Rex v5 pass a `root_cap_npz`;
    Vela iter5 and Rex iter2 do not. Hair IoU of the two capped runs is not comparable with the others.
11. **Rex v5 and Vela iter7 use per-view hair light gains** (`track1_hair_light_gains` front/side/back/top in
    their reports) with light linking (reported, RSH 394–435). The contract allows this for presentation
    only, never as parity evidence.
12. **The held-out camera of Rex is calibrated against the held-out image.** (checked, v5 driver 255–260)
    `_calibrate_heldout_03_04` fits the rear three-quarter camera using that view's reference image and
    masks. The view's hair is not used for fitting the groom, but the view is not independent of the
    evaluation either. *Examined (2026-12-11, `00_prepare_thorbo_step0.py` 72–160):* the camera is fitted
    to skin landmarks of that image (right ear, nose tip, neck centre and width, chin) and to the rule that
    the bare head must lie inside the image's foreground outline. No hair mask and no groom enter it, so
    the view's hair reference stays independent of any reconstruction. What remains: the landmark search
    windows are constants written for this one image, so the camera is hand-anchored, and the foreground
    outline (which includes hair) bounds the head pose. The case uses that camera as frozen.

## C. Geometry and data model

13. **"0.0 mm root drift" is a literal, not a measurement.** (checked, V3 1624) `"root_drift_mm": 0.0` is
    written into the report unconditionally; the unit test asserts the literal. Roots are pinned by
    construction at build time (V3 1331, 1613), which is a different statement from "drift was measured".
14. **A root is a world position only.** (reported, `canonical_scalp.py` 775–842) The triangle index and
    barycentric weights used to sample it are discarded, so nothing re-attaches roots when the head mesh
    changes or deforms. In Blender the hair is an unparented world-space curves object.
15. **The voxel grid is anisotropic and is treated as isotropic.** (checked, V3 181–188, 384) The box is
    0.380 × 0.410 × 0.425 m at 128³, so spacing is 2.99 / 3.23 / 3.35 mm, but one mean spacing is used to turn
    voxel indices back into positions. Heights come out 4.7 % compressed, widths 6.7 % stretched, in the
    style analysis that decides the archetype and hair extent.
16. **The volume box ends 26 cm below the scalp midpoint** (checked, V3 181), which clips long hair.
17. **The guide sculpt can return its input unchanged without saying so.** (checked, V3 1146, 1320–1332) The
    best iterate is replaced only when mean bleed < 2.2 %; if that never happens the initial guides are
    returned with `best_mean_iou` 0.0.
18. **The four "salon layers" are thresholds on one uniform random number** (0.25 / 0.70 / 0.94), independent
    of root position, with no radial offset per layer. (checked, V3 1452–1456) The 25/45/24/6 split is
    therefore fixed for every hairstyle, as the contract suspected.
19. **Fibre thickness has three unrelated definitions.** (checked) Cycles: radius 0.105 → 0.042 mm
    (RSH 28–29). Gaussian tracks: a standard deviation of 0.40 → 0.17 mm in the iter5 script, plus a fixed
    0.22 px² screen-space dilation (reported). Alembic: `root_width_m = 0.00009` in the pure-Python writer
    and `root_radius_m = 0.00009` in the Blender exporter — the same number used once as a width and once as
    a radius.
20. **Serialisation has no full round trip.** (reported) `.cbhair` v2 stores guides only, as float16 (up to
    0.49 mm error at head height); the Gaussian `.ply` and the Alembic file have writers and no reader; three
    incompatible strand `.npz` layouts exist.
21. **Colour handed to Cycles is pre-distorted for Cycles** (luminance exponent, 0.5× root shade, layer gain,
    per-strand noise baked in; reported, V3 1753–1782) and linearisation is gamma 2.2 in some places and
    piecewise sRGB in others.
22. **The three tracks do not share one camera or one light rig.** (reported) Blender derives focal length
    from `fx` only and treats `cx = w/2` as the image centre; the rasteriser uses `fy` and integer pixel
    centres — a half-pixel offset, also present in the Cycles depth used as the Gaussian occluder. Cycles
    uses seven area lights that mirror per view; the Gaussian tracks use three fixed directional lights and
    composite in display-referred space.

## D. Determinism

23. No torch seed or deterministic flag is set anywhere in the fit; the CUDA backward pass accumulates with
    float `atomicAdd`; `torch.sort` on depth keys is not stable; Cycles seed, denoiser type, pixel filter and
    adaptive sampling are inherited from the head `.blend`; the Cycles device falls back
    OptiX → CUDA → CPU silently. (reported) Measured run-to-run variation is in `REPORT.md`.
24. If the CUDA kernel fails to compile, the rasteriser silently falls back to a Python loop that is not
    equivalent after pixel saturation. (reported)

## E. Provenance (details in `docs/hair_license_provenance.md`)

25. `src/moppet/hair/scalp_rectified_flow.py` is labelled "100% clean-room MIT" but contains adapted
    SAFE-Hair code and an adapted any-hair Alembic writer. (checked for `jump_flood_nearest_fill` and for the
    writer's class and method layout; reported for the rest.)
26. The CUDA rasteriser was written after "dissecting" the Inria-licensed reference (reported; the project's
    own `docs/hair_4track_research_and_spec.md:39` says so). No copied lines were found.
27. A blend formula with constants identical to non-commercial reference code appears in three files.
    (checked)
28. The hair reference images are AI-generated, and the six-view Vela set was produced through a cloud
    image-edit API behind a human approval step (reported), so fit targets are reproducible only as frozen
    files. They are frozen and hashed in `manifests/dev_baseline_freeze.json`.
