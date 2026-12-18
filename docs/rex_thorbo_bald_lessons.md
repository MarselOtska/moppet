# Lessons from the Rex Thorbo bald-head build

Written 2026-12-10, after building `out/rexThorbo_bald` with the process in
[`bald_head_photoreal_process.md`](bald_head_photoreal_process.md). This records what worked, what did not, and
what should change before the next character. Read it before starting another bald-head build from reference
photos of a subject with hair.

## Outcome in one paragraph

The front and 45° overlays align tightly (landmark error about 1.1 mm). The profile jaw is still about 3 mm off.
Skin tone matches the references to about ΔE 1 when the two median skin colours are compared, but the strict
per-pixel median ΔE stayed at 8.5–11 in every pass. The build took about 20 render passes, 3.5 hours and 66 million
tokens, against a brief of 2–4 passes. It did not reach 1:1 parity, and with these references it cannot.

## Final numbers

| View | ΔE between median skin colours | Per-pixel median ΔE | Landmark error | Jaw error | Silhouette IoU (hair-free rows) |
|---|---|---|---|---|---|
| Front | 0.75 | 8.52 | 1.04 mm | 2.02 mm | 0.987 |
| 45° | 1.24 | 8.87 | 1.23 mm | 1.17 mm | 0.964 |
| Profile | 1.01 | 10.62 | 2.31 mm | 3.04 mm | 0.984 |
| Back | 2.17 | 9.18 | n/a | n/a | 0.964 |

Face fit: mean vertex move 1.72 mm, max 6.29 mm, all `*_mm` nudges 0.0.

## What worked

### Solve the lights, do not guess them
Cycles is linear in light energy. Render each softbox once per view in scene-linear (256 px, 48 samples), export
Blender's AgX transform as a lookup table, then solve the seven energies and one exposure gain per view by least
squares against the low-pass Lab of the reference skin (`13_fit_lights.py`, fed by
`05_run_studio_pass.py --light-basis`).

- The prediction landed within about 1 L of the real render.
- A search over nine other key directions gave them all zero energy: the gold-standard key position (azimuth 32°,
  elevation 20.5°) was already the best.
- The solved rig is Key ×1.73 and Clamshell ×2.15, with the other five lights near zero.
- Exclude pixels next to reference hair from the fit, except in the back view, where that exclusion removes almost
  all the nape.

### Check what each reference view really is
The "profile" reference is about 52° yaw with 5° of roll, and the torso faces the camera far more than the head
does. Three steps followed from that:

- Reclassify the view as three-quarter in `00_ingest/audit.json` (`06_reclassify_profile_view.py`).
- Solve its camera against the silhouette and landmarks (`08_solve_profile_cam.py`; residual 2.0 px).
- Turn the torso under the head for that render only. A scan over torso yaw found −41°, which took the silhouette
  match from 0.76 to 0.98. The tee has to be skinned to the armature so it follows. The baked model stays in rest
  pose.

### Remove the hair's shadow by symmetry
The bake was 37–44% darker on the subject's left, the side the hair shades. Moving the low-pass colour of each
texel toward its mirror point when the mirror is brighter took the profile tone error from 3.4 to 0.9. It was the
single largest tone improvement of the albedo finishing.

### Fit the neck and shoulders to the silhouettes
The below-chin silhouette match went from 0.89 to 0.97 (front) and 0.875 to 0.97 (back), moving bones by at most
7 mm (`10_fit_neck_shoulders.py`). The collar is a fitted surface `z = a + b·y + c·|x|` through the collar edge
seen in the front, 45° and back references (`11_measure_collar.py`; median residual 1.0 mm).

### Look at the texture unlit, through the cameras
`diag_unlit_views.py` samples the albedo, the raw bake and the roughness map through the solved cameras, with no
lighting. It separates texture faults from lighting faults. Two bugs that had survived several lit passes were
found within minutes this way.

### Print how many texels each correction touched
Two albedo corrections ran without error and changed nothing. The log line "0 texels" is what exposed them.

## What did not work

### Per-pixel ΔE cannot be brought under 3.5 with these references
Every albedo variant moved the low-pass per-pixel error only between 6.2 and 7.4. The causes are in the
references, not the model:

- They are separate shots with inconsistent lighting. One shared rig left the profile 5 L too dark; it needed
  ×1.44 exposure, and the 45° view ×1.20.
- Hair casts shadows on the forehead, temples and ears that a bald render does not have.
- Beard and stubble contrast is sub-millimetre detail that a 1024 px photo baked at about 3.5 texels per mm cannot
  reproduce pixel for pixel.

### The skin metric does not see the scalp
In one pass a bug rendered the whole scalp white, and the tone metric still read 0.99. The skin mask is the
reference's skin, so it excludes everything the reference hair covers. Only looking at the sheet caught it. The
metric cannot stand in for the visual check.

### Settings and edits that were reverted
- **`skin.grazing_cutoff` 0.22** brought in pale grazing samples. The doc value 0.35 is right.
- **Cutting the sideburn out of the hair mask** wiped 2 cm of beard in front of the ear. The bake grows `hair.png`
  by 23 px on the side views before excluding it, so mask edits near the beard need that margin.
- **A beard-coloured fill under the jaw**, biased to the darkest neighbours, rendered as a hard chin strap.
- **Mirror-filling the neck** copied the jaw's shadow line to the other side. Mirror fill is limited to the head.

### First version of the albedo finish
- It flat-filled the eye openings, mouth line and nostrils. Small uncovered holes enclosed by photo coverage must
  keep the bake's content.
- Mottle synthesised from a 92 px forehead patch kept the wrinkle direction and looked woven. Use the radial
  (direction-free) spectrum.
- A luminance-only gain on the shaded cheek turned it saturated orange. Transfer colour per channel.
- Thin dark lines appeared along UV seams, because the head weight was upsampled with zeros outside the islands.
  Normalise the upsampling, and fill in 3D rather than in UV space.

### Corrections that silently did nothing
The ear and pale-patch corrections pulled colour toward a "fill" colour that, near photo coverage, had already
been replaced by the local photo colour. The ratio was 1 and nothing changed. Keep the clear-skin colour as a
separate target.

### The underside of the jaw
The photos see it only at a grazing angle, so the bake smears a pale, texture-less band across it. Treating
downward-facing texels as not covered and filling them with the average colour of the surrounding beard and neck,
plus soft stubble grain, is the best result reached. It still reads as a soft second contour under the chin in the
front view.

### Final exposure and saturation by hand
The light solve runs at 256 px and 48 samples, and its prediction was about 1 L brighter than the final 768 px
render. Correcting by hand took five renders, and the response was not linear: a 4% saturation change moved a by
1.6, b by 2.4 and L by −1.0.

### Returns fell off sharply
Tone error was already 0.78 at the pass tagged `_p7c`. The ten tagged passes after it (`_p8a` to `_p8j`) and the
final runs were visual clean-ups (hairline patches, ear tone, under-jaw) that the metrics did not reward, and some
made the per-pixel number slightly worse.

## Faults to fix at the source

| Where | Fault | State |
|---|---|---|
| Ingest segmentation | Labels ears, upper forehead, neck sides and under-jaw beard as hair or background | Worked around per project in `09_refine_masks.py` |
| `stages/bake_skin_pbr.py`, iris extraction | Lost a small pupil under the lash line to a dark fleck | Fixed, with a regression test in `tests/unit/test_code_review_fixes.py` |
| Skin bake | Covers only about 14–17% of the head UV area for a subject with hair; the rest is fill | Finished per project in `14_finish_albedo.py` |
| Skin bake, neck | The bake region stops above the collar, so the neck is body texture | Worked around by raising `head_weight` on the neck in `10_fit_neck_shoulders.py` |
| Roughness map | Derived from the raw bake, so it keeps a step at the old hairline | Not addressed |
| `base.phenotype`, `base.skin_tint_srgb` | No visible effect when `source_blend_path` is set | Not addressed |
| Process doc, section 7 | "Skin Lab ΔE" does not say whether it is the distance between medians or the median of per-pixel distances | Not addressed; the sheet script reports both |

## What to do differently next time

1. **Name the ΔE definition before starting.** Between-medians is reachable (about 1). Per-pixel is not, for a
   subject with hair photographed in separate shots.
2. **Inspect each reference for its true yaw and torso pose** before the first fit.
3. **Run the light solve before any hand grading**, and trim exposure with a second solve at final resolution
   rather than by hand.
4. **Build the unlit camera views early** and check them after every albedo change.
5. **Stop when the tone metric plateaus** and list the remaining visual faults for a decision, instead of spending
   passes on them unasked.
6. **Tag every render pass and snapshot the scripts.** `moppet` is not a git repository and the untagged
   deliverable files are overwritten by each run. During this build another process edited the scripts and
   re-rendered; the earlier renders had to be recovered from Blender's `.blend1` backup of the studio scene.
7. **Ask for a bald or hair-pulled-back reference** if the scalp matters. Here 78% of the head texture is
   synthesised from clear skin, and it is smoother and pinker than the weathered face.

## Where things are

- Project: `out/rexThorbo_bald`. Scripts: `out/rexThorbo_bald/_scripts`. Look-dev values:
  `_scripts/lookdev.json`.
- Order after a `fit_face` change: `07_rebuild.py fit_face --to=fit_face` → `08_solve_profile_cam.py` →
  `10_fit_neck_shoulders.py` → `09_refine_masks.py` → `07_rebuild.py skin` → `14_finish_albedo.py` →
  `02_calibrate_back_cam.py` → `11_measure_collar.py` → `05_run_studio_pass.py --torso-scan` →
  `05_run_studio_pass.py --light-basis` → `13_fit_lights.py --write` → `05_run_studio_pass.py --samples 192`.
- After a skin-only re-bake: `14_finish_albedo.py` → `--light-basis` → `13_fit_lights.py --write` → final render.
  `07_rebuild.py skin` overwrites `skin_albedo.png` with the raw bake (kept as `skin_albedo.pipeline.png`), so
  `14_finish_albedo.py` must follow every skin bake.
- `14_finish_albedo.py` and `04_qa_parity_sheet.py` were edited by another process after the pass these notes
  describe. The albedo they produce differs from the one described here by under 0.1 of an 8-bit level on average,
  but the code no longer matches the description line for line.
- Two sets of final renders exist: `03_skin/studio_bald` (grade hue 0.4975, saturation 1.08, value 0.905) and
  `03_skin/studio_bald_claude` (grade 0.497, 1.072, 0.95, reconstructed from the backup scene).
