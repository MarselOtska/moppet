# Findings: INGEST

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `INGEST` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/INGEST.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`run_ingest` (src/moppet/stages/ingest.py) handles one reference image per loop pass. For each image it:
- classifies the view from the file name (`classify_view_kind`), then corrects the kind with MediaPipe landmarks;
- runs MediaPipe (a new detector per image) and saves `landmarks.npy`;
- builds the heuristic Lab/backdrop masks, refined by the DINOv2-large + GrabCut matte in `stages/matte.py`, and writes `masks/{head_silhouette,skin,hair,shirt}.png`;
- computes a full-resolution Gabor field (`gabor_hair.npz`) for any view with more than 250 hair pixels;
- for front/3q/profile/back views, loads both Marigold pipelines, infers at 768 px or less, upsamples to full resolution and saves float32 `normal.npy`, `iid_albedo.npy` and `iid_roughness.npy` (reused if the files exist);
- writes yaw, visibility, eyelid and profile side-products, and finally `audit.json`.

Consumers: `refine_face` reads landmarks, masks and normals of front/3q/profile views. `bake_skin_pbr` reads IID albedo and roughness for one chosen view per kind. `hair_gabor_conformed` reads only `part_score` of one front view. `eval/score.py` starts `blender/render_eval_views.py` once (head views, extra views, normal pass), then scores identity, landmarks, silhouette IoU and normal cosine against `audit.views`. `feature_pinmap.py`, `ear_pinmap.py`, `render_multipass_blender` and `blender/render_passes.py` are never called from the pipeline.

## Findings

### INGEST-1. The Marigold cache silently reuses CPU-fallback output and outputs from older images
- category: bug
- severity: P1
- confidence: high. I did not check how often ComfyUI actually makes GpuGuard fail at the moment.
- location: `src/moppet/stages/ingest.py:524-541` (`run_ingest`), `:264-316` (`_extract_marigold_or_fallback`)
- anchor:
  ```
  if np_f.exists() and ia_f.exists() and ir_f.exists():
      normal_path, iid_alb_path, iid_rgh_path = str(np_f), str(ia_f), str(ir_f)
  ...
  if m_backend != "marigold_v1_1_cuda":
      warnings.append(f"{img_file.name}: used {m_backend} (CUDA Marigold unavailable)")
  ```
- problem: The default policy is `gpu_policy="fail_fast"`. When ComfyUI holds the GPU, `GpuGuard` raises `GpuBusyError` (core/gpu_guard.py:126-127). Line 311 catches it, and the CPU "shape-from-shading" normals and Retinex albedo are saved under the same file names as real Marigold output. Every later run takes the cache branch, which never checks the backend and never adds the warning. From then on, `refine_face` fits against low-quality normals and `bake_skin` de-lights with a fake albedo, and nothing in `audit.json` says so. The cache is keyed only by file existence, so a reference image that is re-exported under the same name also keeps its stale Marigold maps. Because the guard is checked separately for each view, one run can also mix Marigold and fallback maps across views.
- evidence: Read ingest.py:264-338 and 524-541, and gpu_guard.py:90-141. No sidecar records the backend or the image hash.
- fix: Next to the three files, write `marigold_meta.json` containing `{backend, sha1 of the image bytes, processing_res, steps, ensemble}`. Reuse the cache only if the backend is `marigold_v1_1_cuda` and the hash matches. Otherwise recompute; if the GPU is still busy, add the fallback warning again and set a `ReferenceView` field (for example `marigold_backend`). Better still, put the cache in a shared content-addressed folder (for example `.cache/ingest/<sha1>/`): `audit.json` already stores absolute paths, so consumers need no change, and repeated runs on the same reference folder stop re-storing identical maps (this is likely a large share of the 41 GB).
- impact: Removes a silent and permanent quality loss in the face fit and the skin bake. A shared cache removes duplicate ingest data across runs of the same subject.
- verify: Unit test: put a fallback-generated cache plus meta in place and assert that `run_ingest` recomputes or warns. Then run with `gpu_policy="fail_fast"` while the GPU is busy, rerun, and check the warning in `audit.json`.
- risk: Existing caches have no meta file and will be recomputed once.

### INGEST-2. Both Marigold pipelines are loaded from disk again for every view
- category: waste-time
- severity: P1
- confidence: high. I did not time a load.
- location: `src/moppet/stages/ingest.py:287-304` (`_extract_marigold_or_fallback`), called once per view at `:533`
- anchor:
  ```
  pipe_n = diffusers.MarigoldNormalsPipeline.from_pretrained(
      norm_id, variant="fp16", dtype=torch.float16
  ).to("cuda")
  ...
  del pipe_n
  ```
- problem: For each qualifying view (front, 3q left/right, profile left/right, back, including "- Copy" duplicates and body shots that end up classified as "front"), the code loads the normals pipeline, moves it to CUDA, deletes it, then does the same for the IID pipeline. With N such views that is 2N full SD2-sized pipeline loads and 2N host-to-GPU transfers. It also runs `find_marigold_model` 2N times.
- evidence: Read the function. It has no module-level cache. `run_ingest` calls it inside `for img_file in img_files`.
- fix: Split ingest into two phases. In phase 1, loop over the views as now but only collect `(v_dir, img_rgb)` for views that need Marigold. In phase 2, take GpuGuard once, load the normals pipeline once, run all views (or pass a list of PIL images; diffusers Marigold accepts a batch), free it, then do the same with the IID pipeline. Keep the per-view resize and save code.
- impact: Pipeline loads drop from 2N to 2 (with N of about 6-10, 10-18 fewer loads, each several seconds of disk and PCIe work). Inference cost is unchanged.
- verify: Log the load count and time the ingest wall clock before and after. Outputs should be bit-identical, or equal within diffusers' nondeterminism; compare `normal.npy` with `np.allclose`.
- risk: Holding the guard for the whole batch blocks ComfyUI for longer. Release it between the two pipelines.

### INGEST-3. Marigold maps are stored as float32 at full image resolution, and back views get maps that nothing reads
- category: waste-disk
- severity: P1
- confidence: high for the consumers, which I found by Grep.
- location: `src/moppet/stages/ingest.py:306-310, 526, 537-539`
- anchor:
  ```
  n_full = cv2.resize(n_small, (w, h), interpolation=cv2.INTER_LINEAR)
  ...
  if kind in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right", "back"):
  ...
  np.save(normal_path, n_map)
  ```
- problem: Marigold runs at 768 px or less on the long side. The result is bilinearly upsampled to the source resolution and saved as float32 `.npy` (18-48 MB each for normal and albedo). That adds no information. The only consumers resize again on load:
  - `refine_face.py:504` resizes the normal to the raster size;
  - `score.py:141` resizes it to the 640 px render;
  - `bake_skin_pbr.py:726-727` uses the albedo inside a σ=28 px blur and uses the roughness.

  No stage reads these maps for `back` views: `refine_face.py:1164` and `bake_skin_pbr.py:702` restrict to front/3q/profile, `score.py:286` uses front only, and nothing reads `cam["normal_path"]`.
- evidence: Grep for `normal_path|iid_albedo|iid_roughness|normal.npy` over src/blender/eval. The only readers are refine_face.py:1176-1177, bake_skin_pbr.py:726-727 and score.py:286-288.
- fix:
  1. Save the 768-px maps (`n_small`, `alb_small`, `rgh_small`) as float16, or the albedo and roughness as 8-bit or 16-bit PNG.
  2. In `bake_skin_pbr.py:726-727`, resize on load with `cv2.resize(..., (iw, ih), INTER_LINEAR)` and clip, then renormalise the normals. `refine_face` and `score` already resize.
  3. Remove `"back"` from the kind list at ingest.py:526.
- impact: About 10-14x less disk per head view (for example 2048² float32 at 50 MB becomes 768² float16 at 3.5 MB). One Marigold pair is saved per back view.
- verify: Normals become one bilinear step instead of two, with float16 rounding of about 1e-3. Compare `normal_cosine_front` and the fit losses in `refine_face`, plus the baked skin albedo (PSNR above 45 dB is expected), before and after.
- risk: Any external tool that expects full-resolution `.npy` files. I found none in src, blender, eval or web.

### INGEST-4. The full-resolution Gabor field is computed and stored for every view, but only one front view's `part_score` is read
- category: waste-time
- severity: P1
- confidence: high
- location: `src/moppet/stages/ingest.py:516-522`, `compute_gabor_orientation_field` `:49-93`
- anchor:
  ```
  if (masks["hair"] > 127).sum() > 250 and kind not in ("eye_closeup",):
      tangent, coh, part_score = compute_gabor_orientation_field(img_rgb, masks["hair"] / 255.0)
      ...
      np.savez_compressed(gabor_file, tangent=tangent, coherence=coh, part_score=part_score)
  ```
- problem: Each view runs 36 orientations × 2 `filter2D` passes (15² and 21² kernels) plus 3 full-frame `np.where` per orientation, at full resolution, and writes a 4.5-5 MB npz. This includes hand, viseme, expression, body and duplicate views. The real consumer is `hair_gabor_conformed.py:130-152`, which reads only `g["part_score"]` of the single chosen front view (top 42% band). `hair_3dgstrands.py:322-336` loads `tangent` for front, back and profile_right into `gabor_views`, which is never used afterwards. It also reads the key `"confidence"`, while ingest writes `"coherence"`, so that path always falls back to ones.
- evidence: Grep for `gabor_hair|part_score|coherence|gabor_views`: only these readers exist, and `gabor_views` appears only at lines 322 and 329.
- fix: In ingest, compute Gabor only for `kind == "front"` views that downstream treats as neutral head views (the same filter as INGEST-11). Store `part_score` alone as float16, optionally cropped to the top 42%. Delete the dead `gabor_views` block in `hair_3dgstrands.py:321-336`, or fix its key if someone plans to use it.
- impact: About 140 MB less disk per run (around 29 of 30 npz files) and several seconds of CPU per non-front view (roughly 2-3 minutes per run at 30 views).
- verify: `detect_gabor_part_and_sweep` must return the same `(part_x, sweep_sign)` before and after; float16 changes `part_score` by less than 1e-3. The test `test_skin_and_hair.py:102` still covers the function.
- risk: A future consumer of `tangent` would need it re-enabled.

### INGEST-5. Duplicate images are fully processed, and every stage then filters them out again by name
- category: duplication
- severity: P2
- confidence: high for the code path. I did not check the actual duplicate count in the reference folders.
- location: `src/moppet/stages/ingest.py:435-451` (file list), `:460-599` (loop)
- anchor:
  ```
  img_files = [
      p for p in img_files
      if p.name.lower() not in ignored_names and "palette" not in p.stem.lower()
  ]
  ```
- problem: Ingest only drops duplicates if `pack.json` lists them. A "X - Copy.png" therefore gets MediaPipe, DINOv2 matte, Gabor and, if it is a head kind, two Marigold runs, writing up to about 100 MB. Downstream code removes these views again by name in at least 10 places: score.py:263, bake_skin_pbr.py:688, refine_face.py:350/1036/1493, hair_fit.py:189, hair_gabor_conformed.py:121/196/251, hair_sil_fit.py:49, full_sil_fit.py:185/273/355, body_cam.py:106. A duplicate with any other name (for example "front (2).png") is not caught anywhere and is counted twice in the fit.
- evidence: Grep `copy` across src.
- fix: In `run_ingest`, hash the decoded pixels (`hashlib.sha1(img_rgb.tobytes())`) before any processing. When an image is a duplicate, skip all processing, add a warning, and either leave it out of `views` or add it with a new `duplicate_of` field and the original's paths. `full_sil_fit.py:271-275, 355` copies cameras onto "- Copy" views, so check that it still works.
- impact: Saves one full set of per-view work and disk per duplicate, and makes duplicate handling independent of file names.
- verify: Unit test with two identical images under different names: one ingest folder, one warning. Then a full run: `cameras.json` and the fit metrics are unchanged for the original views.
- risk: Code that expects a "- Copy" entry in `audit.views` (full_sil_fit's camera sync) must handle the duplicate being missing, or use `duplicate_of`.

### INGEST-6. Scoring compares renders against a reference view chosen by a different rule, and ignores whether the render camera was calibrated
- category: bug
- severity: P1
- confidence: medium. The mismatch needs a run where the last view of a kind in audit order is not the one with the preferred `pnp_landmarks` camera. I did not inspect real `cameras.json` files.
- location: `src/moppet/eval/score.py:256-298` (`run_evaluation`); `blender/render_eval_views.py:120-131, 168-183, 213-224`
- anchor:
  ```
  for v in audit.views:
      ...
      ref_by_kind[v.kind] = v
  ```
  and in the Blender script:
  ```
  if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":
      cameras_by_kind[c["kind"]] = c
  ```
- problem: `render_eval_views` keeps the last camera of each kind among `pnp_landmarks` cameras, falling back to the last one overall. `score.py` keeps the last audit view of each kind, whatever the camera method, and also considers views that may not be in `cameras.json`. When the two picks differ, identity, landmark error, silhouette IoU, normal cosine and the overlay sheets all compare the render from camera A with reference image and masks B.

  When a kind has no camera, the script uses an uncalibrated 85 mm orbit camera at 640×640 and sets `calibrated_flags[vname]=False`. `score.py` never reads `res.payload["calibrated"]`, so it still reports metrics, and `_normal_cosine` stretches the non-square reference normals onto a square render.
- evidence: Read both files. `calibrated` is written at render_eval_views.py:233 and never read (score.py only uses `.get("renders")`).
- fix: In `render_eval_views.py`, write `"camera_names": {vname: matched_cam["name"]}` into the payload (the cameras.json entries include `"name"`). In `score.py`, pick `front_ref`, `tq_ref` and `prof_ref` by those names from `{v.name: v for v in audit.views}`, and set every metric to None, or record it as a gate failure, for views where `calibrated[v]` is False.
- impact: Metrics are always computed against the same view and camera as the render.
- verify: Test with a fake `audit`/`cameras.json` in which the pnp front view is not last; assert that `front_ref.name` equals the camera's name. Compare `metrics.json` before and after on an existing run.
- risk: Values in `metrics.json` change wherever the old pairing was wrong; `eval/thresholds.yaml` is not involved.

### INGEST-7. Silhouette IoU stretches each mask to its own bounding box, so width, height and scale errors do not show
- category: quality-limit
- severity: P1
- confidence: high
- location: `src/moppet/eval/score.py:111-132` (`_silhouette_iou`)
- anchor:
  ```
  def crop_norm(m: np.ndarray, size: int = 256) -> np.ndarray:
      ys, xs = np.nonzero(m)
      sub = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
      return cv2.resize(sub, (size, size), interpolation=cv2.INTER_NEAREST) > 0
  ```
- problem: Each mask is cropped to its own bounding box and resized to 256×256 independently. Any scale, translation or aspect-ratio error is removed before the IoU is computed. A head 20% too wide, or a jaw 10% too long, can still score near 1. The renders come from calibrated cameras at the reference aspect ratio (`_apply_opencv_camera` sets `resolution_y = 640*ih/iw`), so a pixel-aligned IoU is possible and is what `feature_pinmap.py:261-264` does.
- evidence: Read the function and render_eval_views.py:47-75.
- fix: For calibrated views, resize the reference mask to the render size with `INTER_NEAREST` and compute IoU directly, optionally restricted to rows above the chin plus a margin, as in feature_pinmap's `y_cut`. Keep the bbox-normalised value as a separate `silhouette_shape_iou` if the trend is wanted, and return None for uncalibrated views (INGEST-6).
- impact: The silhouette metric starts reflecting real fit errors.
- verify: Synthetic test: a reference ellipse against the same ellipse widened 15% must give IoU below 0.9 (the old code gives about 1.0). Compare `silhouette_iou_front/tq/profile` on existing runs; expect lower values.
- risk: Changes the metric values that dashboards and agents use; thresholds.yaml is not involved.

### INGEST-8. Identity cosine compares a full studio photo with a render on a black background, and reloads the model for every call
- category: bug
- severity: P2
- confidence: medium. I did not check how much the background moves the DINOv2 CLS token for this subject.
- location: `src/moppet/eval/score.py:57-79` (`_compute_identity_cosine`), call sites `:280-282, :291-293`
- anchor:
  ```
  proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
  mdl = AutoModel.from_pretrained(model_id, local_files_only=True).eval()
  ...
  i1 = proc(images=Image.fromarray(ref_rgb), return_tensors="pt")
  ```
- problem: `ren_rgb` comes from `Image.open(render).convert("RGB")` on a transparent EEVEE PNG. Dropping the alpha leaves black wherever the render is transparent, while `ref_rgb` is the whole reference photo with its studio backdrop, clothing and hair. The CLS cosine of whole 224-px centre crops is therefore driven by background and framing, not by the face, although the docstring says "face-crop embedding". The model is also loaded from disk again on every call (twice per eval) and runs on CPU.
- evidence: Read lines 57-79 and 279-293, and render_eval_views.py:147 (`film_transparent = True`).
- fix: Composite both images onto the same neutral grey: the render using its alpha, the reference using `masks/head_silhouette.png`. Crop both to the same face box, from the reference `landmarks.npy` bounding box padded by 25%, mapped into render pixels by the size ratio. Load the model once (cache it at module level, or pass it in) and run both crops in one batch under `torch.no_grad()`.
- impact: Identity cosine reflects the face. One model load per eval instead of two.
- verify: Compare `identity_cosine_front/tq` before and after on 2-3 runs. Sanity test: the reference against itself composited on black should give about 1.0 after the fix, and visibly less before it.
- risk: The metric's values change.

### INGEST-9. The normal-cosine pass renders lashes, brows and eyes with their real materials inside the skin mask
- category: bug
- severity: P2
- confidence: medium. I confirmed that lashes and brows are separate objects (`blender/build_lashes_brows.py:305, 341`); I did not open a final blend to list every mesh.
- location: `blender/render_eval_views.py:203-224` (normal pass); `src/moppet/eval/score.py:135-154` (`_normal_cosine`); `src/moppet/stages/ingest.py:178-181, 227` (skin mask includes the landmark hull)
- anchor:
  ```
  for o in bpy.data.objects:
      if o.type == "MESH" and o is not body and "hair" in o.name.lower():
          o.hide_render = True
  ```
- problem: Only `body` gets the normal override material, and only meshes with "hair" in the name are hidden. `{prefix}_eyelashes`, `{prefix}_eyebrows`, the eye and cornea meshes and the teeth stay visible with their beauty shaders under the Raw view transform. `_normal_cosine` decodes those colours as normals (`rgb*2-1`). The validity mask is the reference `skin.png`, which contains the convex hull of all 468 landmarks (`face_oval`), so the brow, lash and eye areas count toward the mean. White sclera decodes to about (0.58, 0.58, 0.58), cosine about 0.58; dark lashes decode to about -0.58. This biases `normal_cosine_front` downward by an amount that depends on brow and lash coverage.
- evidence: Read the render script and `_normal_cosine`. `face_oval` is filled from `cv2.convexHull(pts468)` and merged into `skin`.
- fix: In the normal pass, set `hide_render=True` on every mesh object except `body`, and restore them afterwards. Optionally, in `_normal_cosine`, also remove the eye polygons from `landmarks.npy` (as `bake_skin_pbr.py:782-793` does) from `valid`.
- impact: Removes a systematic bias in the one geometric-detail metric.
- verify: Compare `normal_cosine_front` before and after; expect it to rise. Check `eval_front_normal.png` visually: there should be no coloured lashes or brows.
- risk: None for the asset; the metric values change.

### INGEST-10. The DINOv2-large matte model stays on the GPU in fp32 for the whole build, without GpuGuard, and its failures are hidden
- category: waste-memory
- severity: P2
- confidence: high
- location: `src/moppet/stages/matte.py:14-27` (`_load_dinov2`); `src/moppet/stages/ingest.py:498-506`
- anchor:
  ```
  _MODEL = AutoModel.from_pretrained(_MODEL_ID, local_files_only=True).eval().to(dev)
  ...
  except Exception as _e:
      pass
  ```
- problem: dinov2-large (about 304M parameters) is loaded in fp32 (about 1.2 GB) into a module global and never released. `MoppetProject.build` runs all stages in one process (pipeline.py:185-186), so this memory stays in use during Marigold (whose guard needs 6 GB free), the PyTorch face fit and the skin bake, on a 24 GB card shared with ComfyUI. The model is loaded outside any `GpuGuard`. An out-of-memory error or a missing checkpoint falls back to the heuristic mask with no warning in the audit.
- evidence: Read matte.py fully and ingest.py:498-506. No other code frees `_MODEL`.
- fix: Add `release_dinov2()` to matte.py (`_MODEL=_PROC=None; torch.cuda.empty_cache()`) and call it after the ingest loop. Load with `torch_dtype=torch.float16` on CUDA. Wrap the first load in `GpuGuard(min_free_mb=2048, policy=gpu_policy)`. In ingest, replace `pass` with `warnings.append(f"{img_file.name}: matte refine skipped ({type(_e).__name__})")`.
- impact: About 1.2 GB more free VRAM for the rest of the build (about 0.6 GB during ingest with fp16).
- verify: Log `torch.cuda.memory_allocated()` after ingest, before and after. fp16 can flip a few boundary pixels; compare `head_silhouette.png` IoU (expect above 0.999) on 3 views.
- risk: Minimal.

### INGEST-11. View roles depend on one reference pack's file names, and each stage re-derives them its own way
- category: quality-limit
- severity: P2
- confidence: high for the code paths. I did not check them against real file lists.
- location: `src/moppet/stages/ingest.py:21-46` (`classify_view_kind`), `:379-381` (`_sample_palette`); call site of `fit3d/skin_mask.py` at `src/moppet/stages/refine_face.py:1243, 1259`
- anchor:
  ```
  if any(k in s for k in ("body_front", "full_front", "fullbody", "standing")):
      return "body_front"
  ...
  if any(k in s for k in ("front", "03-01")):
  ```
- problem:
  - The body tokens only match with an underscore. "02-01-full-body-front.png" or "body-side.png" fall through to `front` or `profile_*`, so they get Marigold maps, compete as "front" in ingest's `shared_skin_lab` (the first front view in sorted order) and drive the Gabor and palette choices.
  - Codes such as "03-01", "06-04" and the `("02-","04-","05-","06-")` prefixes (ingest.py:380; refine_face.py:1029; hair_gabor_conformed.py:121; bake_skin_pbr.py:709 `lo.startswith("03-")`) only fit one pack's numbering.
  - `build_true_skin_mask` gets `is_profile=("profile" in rv.name.lower())` rather than `rv.kind`. A profile named "...side..." or "03-03..." uses MediaPipe seeds on a profile, and `"back" in rv.name` skips by name.
- evidence: Read `classify_view_kind`, `_sample_palette`, refine_face.py:1022-1049 and 1243-1260, and the Grep results listed under INGEST-5.
- fix:
  1. Normalise separators (`s = re.sub(r"[\s_-]+", "_", s)`) before matching, so the body tokens catch hyphenated names.
  2. Have ingest compute a single `role` field on `ReferenceView` (`head_neutral | body | expression | detail | duplicate`) from kind, tokens and face size, and have downstream filters use `rv.role`.
  3. Pass `is_profile=rv.kind.startswith("profile")` and skip on `rv.kind` rather than on name substrings at refine_face.py:1243/1259.
- impact: Other subjects' reference packs get correct view roles; fewer wasted Marigold runs.
- verify: Parametrised unit test of `classify_view_kind` over hyphen, underscore and space variants. On the existing vela pack, the kinds in `audit.json` must be unchanged.
- risk: Re-classifying a view can change which views feed the fit. Diff the old and new `audit.json` kinds for existing packs first.

### INGEST-12. MediaPipe detection exists three times, builds a new detector per call, and scoring repeats detections
- category: duplication
- severity: P3
- confidence: high
- location: `src/moppet/stages/ingest.py:341-362` (`_detect_landmarks_view`); `src/moppet/base/landmark_map.py:128-148` (`detect_mediapipe_landmarks_2d`); `src/moppet/ingest/face_landmarks_v2.py:638-661` (`_run_mediapipe_rgb`); `src/moppet/eval/score.py:37-38, 367`
- anchor:
  ```
  detector = mp_vision.FaceLandmarker.create_from_options(opts)
  mp_img = mp.Image.create_from_file(str(img_path))
  ```
- problem: The three functions are near-copies. Each builds a `FaceLandmarker` per call and never `close()`s it (about 30 per ingest). `mp.Image.create_from_file` decodes each image a second time after PIL. In score.py, `_compute_mediapipe_landmark_error` runs detection again on the front reference, although `front_ref.landmarks_path` exists (the overlay loop at :366 loads it). The front render is detected twice (:38 and :367).
- evidence: Read all three functions and score.py.
- fix: Keep one helper in `landmark_map.py`, `detect_mediapipe_landmarks_2d(image: Path | np.ndarray, model_path)`, with a module-level cached detector. Have ingest call it with the already-decoded `img_rgb`. In score.py, load `landmarks.npy` for the reference and detect each render once, reusing the result in the overlay loop.
- impact: Seconds per run and fewer leaked native handles. Results are identical, because the detector and inputs are the same.
- verify: `np.allclose` on `landmarks.npy` before and after; `landmark_error_mm` unchanged.
- risk: MediaPipe from an array needs a contiguous uint8 SRGB image; `_run_mediapipe_rgb` already shows how.

### INGEST-13. Ingest computes and writes landmark side-products that nothing reads, and the dual detector is never used outside tests
- category: dead-code
- severity: P3
- confidence: high
- location: `src/moppet/stages/ingest.py:543-575`; `src/moppet/ingest/face_landmarks_v2.py:59-216, 618-946`; `src/moppet/ingest/__init__.py`
- anchor:
  ```
  lm_vis_path = str(v_dir / "landmark_visibility.npy")
  ...
  eyelid_lm_path = str(v_dir / "eyelid_landmarks.npy")
  ...
  profile_lm_path = str(v_dir / "profile_landmarks.json")
  ```
- problem: `landmark_visibility.npy`, `eyelid_landmarks.npy`, `profile_landmarks.json` and `estimated_yaw_deg` are written for every face view. Grep for `landmark_visibility|eyelid_landmarks|profile_landmarks|estimated_yaw` finds only schema.py and ingest.py. `eyelid_only_mp` is always False. The `DualLandmarkDetector`, FFHQ alignment, the RTMPose/YOLOX ONNX helpers and the 5-point heuristic (about 450 lines) are imported only by `tests/unit/test_phase2_landmarks_rig_and_fit.py`. Production uses the single-pass `_detect_landmarks_view`, so the README's "dual landmark" claim does not describe the running pipeline. The whole block sits inside `except Exception: pass`.
- evidence: Grep `DualLandmarkDetector|align_face_ffhq` (src/moppet/ingest only, plus tests) and the output file names above.
- fix: Remove ingest.py:543-575 except what is needed for the kind correction (which already happens at :476-494). Delete `DualLandmarkDetector`, `_run_yolox_face_bbox`, `_run_rtmpose106_onnx`, `_heuristic_5pt_landmarks`, `_bbox_from_mask_or_image`, `align_face_ffhq`, `FFHQAlignment`, `LandmarkResult` and `transform_points` together with their tests, or deliberately wire the profile contour landmarks into refine_face. Keep the schema fields as optional for reading old `audit.json` files.
- impact: About 450 fewer lines and less per-view work.
- verify: The test suite passes after the matching test removals; `audit.json` is unchanged except for the null fields.
- risk: None for outputs.

### INGEST-14. Eval code that no caller reaches, with hardcoded paths and wrong data-pass encoding, and one render that nothing uses
- category: dead-code
- severity: P3
- confidence: high
- location: `src/moppet/eval/feature_pinmap.py` (whole file, 525 lines); `src/moppet/eval/ear_pinmap.py` (whole file, 295 lines); `src/moppet/eval/render_passes.py:654-686` (`render_multipass_blender`); `blender/render_passes.py` (whole file); `blender/render_eval_views.py:188` (`body_front`)
- anchor:
  ```
  art = Path(r"C:\Users\user\.gemini\antigravity-cli\brain\3b0c5de5-ae68-44bc-ab08-0ce355950df4")
  ...
  scene.view_settings.view_transform = "Standard"
  ```
- problem:
  - Grep for `pinmap|run_pre_render_feature_map|run_ear_zoom_pinmap` finds only the two modules themselves. Their only entry point is a `__main__` with absolute paths into another tool's scratch folder and view names fixed to "03-01-front-head" and similar. feature_pinmap's 45° gate only ever looks up `"03-02-45-degree-head"`, so it silently never runs for other packs.
  - `render_multipass_blender` has no callers; the only test just `py_compile`s the Blender script. That script encodes the normal and depth passes under the "Standard" view transform (sRGB OETF), and its normal material leaves Z pointing away from the viewer. Both contradict the `+Z toward viewer` convention in render_passes.py's docstring.
  - `render_eval_views` renders `eval_body_front.png`, which score.py never reads (Grep for `body_front` in score.py: none).
- evidence: The Grep results above, and reading all four files.
- fix: Delete feature_pinmap.py, ear_pinmap.py, `render_multipass_blender` and blender/render_passes.py, and update the py_compile assertion in `tests/unit/test_phase4_wardrobe_lod_passes_and_mcp.py:462-464`. Drop the `("body_front", ...)` entry at render_eval_views.py:188. If the Blender pass renderer is kept instead, set `view_transform="Raw"` for the data passes and use `(0.5, 0.5, -0.5)` as in render_eval_views.py:92.
- impact: About 900 fewer lines and one fewer EEVEE render per eval.
- verify: The test suite passes; `metrics.json` is unchanged.
- risk: Manual users of the pinmap scripts, which cannot run anyway without the hardcoded scratch files.

## Checked and found sound
- Normal conventions agree: Marigold uses +X right, +Y up, +Z toward the viewer; the CPU fallback and `render_eval_views` use the same, because the `(0.5,0.5,-0.5)` multiply undoes the Z-forward camera space of Blender's Vector Transform; the PNG is written with the "Raw" view transform. This is from my knowledge of Blender's EEVEE/Cycles behaviour; I did not run Blender.
- Marigold IID albedo is treated as sRGB in `ratio_delight_image` (bake_skin_pbr.py:70), which matches the appearance model's `prediction[0]`. `prediction[1][...,0]` is the roughness channel of the material output.
- `estimate_head_yaw_deg` and `compute_landmark_visibility` use the same sign convention: +yaw means facing image right, which hides subject-left (lat > 0).
- `_apply_opencv_camera` (render_eval_views.py:47-75) converts OpenCV K/R/t correctly: the flip, the horizontal sensor fit, and shift_y divided by width.
- `matte.refine_foreground` runs DINOv2 inference under `torch.no_grad()`, and the refined mask is ANDed with the heuristic mask, so it can only carve, never grow.
- The facing-direction correction (ingest.py:476-483) sets "right" when the nose is to the image right, which matches the `profile_right` +90° hint in face_landmarks_v2.
- `compute_per_feature_errors` rescales the rendered landmarks into reference pixels before converting to millimetres (score.py:370-372), so the overlay deltas are measured at the same scale.
