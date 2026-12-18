# Verdicts: INGEST

> **Validator verdicts (2026-12-09)** on `../findings/INGEST.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

INGEST-1 — CONFIRMED — severity P1 (reviewer said P1)
evidence: src/moppet/stages/ingest.py:530-531 `if np_f.exists() and ia_f.exists() and ir_f.exists():` / `normal_path, iid_alb_path, iid_rgh_path = str(np_f), str(ia_f), str(ir_f)`. No backend check, no warning, no sidecar. :311 `except Exception as e:` catches GpuBusyError and every other error.
correction: The trigger list is too narrow. Fallback maps are also cached after `--cpu-only` or MCP `use_gpu_marigold=False`, after free VRAM < 6144 MiB (which includes the DINOv2-large matte already held by the same process), and after a missing model, an import failure or an OOM. The fix is sound, but the cache key must also include the model id/revision. Under "risk", add that a shared cache no longer frees space when a run folder is deleted.

INGEST-2 — PARTLY — severity P2 (reviewer said P1)
evidence: ingest.py:288-293 `pipe_n = diffusers.MarigoldNormalsPipeline.from_pretrained(` … `del pipe_n`. It is called once per qualifying view at :533 inside `for img_file in img_files`.
correction: The facts hold. This is a time cost, not a correctness bug. Fix: as far as I recall, diffusers' Marigold preprocessor rejects a list of images with different sizes, and reference images vary in size, so a list batch will fail. Keep one resident pipeline and call it once per image. Loading once also changes the per-view guard behaviour: all views get Marigold, or all get the fallback.

INGEST-3 — PARTLY — severity P2 (reviewer said P1)
evidence: bake_skin_pbr.py:74 `raw_shading = np.clip(p_lum / np.maximum(a_lum, 0.04), 0.25, 3.0)` and :412 `cv2.remap(rgh.astype(np.float32), u, v, ...)`, where u,v are full-resolution photo pixels.
correction: "Every reader resizes on load" is false for the skin bake. It uses albedo element-wise against the full-resolution photo and remaps roughness with full-resolution coordinates. A 768-px map would crash (broadcast error) or be sampled misaligned. That makes fix step 2 mandatory, and it must cover both maps. The "renormalise normals" part belongs to refine/score, which already do it; the bake reads no normals. The unused maps also include front/3q/profile-kind views that refine_face (:1027-1061) and the bake's `_is_non_head` drop by name, not only back views.

INGEST-4 — PARTLY — severity P2 (reviewer said P1)
evidence: hair_gabor_conformed.py:151-152 `part_score = g["part_score"]` / `col_score = (part_score[: int(h * 0.42), :] * top_band).sum(axis=0)`, where h and w come from the full-resolution hair.png.
correction: The only live reader uses part_score at full reference resolution, so its shape must match hair.png. Do not downsample it; the proposed float16 or top-42% crop is fine. That reader runs only when hair_fit resolves to the Gabor archetype (default `auto` with mid-length hair, or when auto-detection fails). `hair_3dgstrands.py` cannot be reached from the pipeline (only a test imports a helper from it), so its `gabor_views` and `"confidence"` bug are dead code. The "4.5-5 MB per npz" figure is unverified: measure it.

INGEST-5 — CONFIRMED — severity P3 (reviewer said P2)
evidence: ingest.py:448-451 filters only on `ignored_names` and "palette". The downstream " - copy" filters exist where cited.
correction: The double counting happens only in refine_face's view_targets. The bake, score and hair_fit each keep one view per kind. Under "risk", add that eval/tier_a.py:137 lists the `00_ingest` folders, so dropping a duplicate's folder changes the Tier A rows.

INGEST-6 — CONFIRMED — severity P2 (reviewer said P1)
evidence: render_eval_views.py:130 `if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":` against score.py:265 `ref_by_kind[v.kind] = v`. score.py never reads `calibrated` (:256 reads only "renders").
correction: Lower the severity. These metrics feed no gate: `failures` in score.py:305-311 checks only bones, morphs and hair triangles. Besides the camera-method preference, the two rules also iterate different sets: cameras.json omits views that refine_face drops by name (see (d)). The fix is sound, because cameras.json entries carry "name".

INGEST-7 — PARTLY — severity P3 (reviewer said P1)
evidence: score.py:129-130 `a = crop_norm(ref_b)` / `b = crop_norm(ren_m)`. Each mask is cropped to its own bounding box and resized to 256².
correction: The mechanics are true, but the value feeds no threshold and no gate. The Tier A gate `silhouette_iou_min: 0.995` is computed separately by eval/tier_a.py:35-38 (pixel-aligned, both masks scaled together to a 2048 long edge). The real impact is a misleading `metrics.json` / MCP number. The fix is fine, or it could reuse eval/metrics.iou.

INGEST-8 — CONFIRMED — severity P3 (reviewer said P2)
evidence: score.py:281 `ren_rgb = np.array(Image.open(rendered["front"]).convert("RGB"))`; render_eval_views.py:147 `film_transparent = True`; score.py:66-67 call from_pretrained on every call, on CPU.
correction: The metric is ungated (reported only), so the severity is lower. The fix is sound.

INGEST-9 — CONFIRMED (mechanism); NEEDS-RUN (magnitude) — severity P3 (reviewer said P2)
evidence: render_eval_views.py:209 `if o.type == "MESH" and o is not body and "hair" in o.name.lower():`. build_lashes_brows.py:305/341 names the objects `{prefix}_eyelashes` / `{prefix}_eyebrows`, and both are built by build_base_hd.py:33.
correction: The size of the bias needs a run: compare `normal_cosine_front` with every non-body mesh hidden against the current value. The metric is ungated.

INGEST-10 — PARTLY — severity P2 (reviewer said P2)
evidence: matte.py:46-48 `try: proc, model = _load_dinov2()` / `except Exception: return (heur...)`. Load failures are swallowed inside refine_foreground. Only inference errors reach ingest's `pass`.
correction: The proposed fp16 load breaks as written. The processor returns float32 `pixel_values`, the half-precision model then raises a dtype mismatch, and ingest's `pass` silently drops back to the heuristic mask on every view. Cast the inputs to half as well. Wrapping the load in a fail_fast GpuGuard would make masks depend on ComfyUI's state; prefer a CPU fallback or the "wait" policy. Add to "impact" that the resident model lowers the free VRAM seen by Marigold's 6144 MiB guard (INGEST-1).

INGEST-11 — PARTLY — severity P3 (reviewer said P2)
evidence: refine_face.py:1221 `if params.known_cameras and Path(params.known_cameras).exists():` encloses :1243 and :1259 (`is_profile=("profile" in rv.name.lower())`).
correction: The third bullet applies only on the non-default known_cameras path. "body" names are filtered by name in the palette (ingest.py:380), refine, bake, score and hair_fit, so the real cost is wasted Marigold/Gabor work and a wrong kind. `shared_skin_lab` is used only for views without landmarks. Fix step 1 breaks classification: turning "-" into "_" stops "03-01", "45-degree", "eye-close", "06-04" and `startswith("04-")` from matching, so vela kinds change. Normalise the tokens the same way.

INGEST-12 — CONFIRMED — severity P3 (reviewer said P3)
evidence: landmark_map.py:142-143 `detector = mp_vision.FaceLandmarker.create_from_options(opts)` / `mp_img = mp.Image.create_from_file(...)` is the same as ingest.py:353-354. score.py:37-38 and :367 repeat detection.
correction: none. Check equality on RGBA PNGs, where create_from_file gives SRGBA while PIL gives RGB.

INGEST-13 — PARTLY — severity P3 (reviewer said P3)
evidence: Grep for landmark_visibility|eyelid_landmarks|profile_landmarks|estimated_yaw finds only schema.py, ingest.py, ingest/__init__ and tests. Workbench/src has no matches.
correction: README.md does not claim a "dual landmark" detector. That text is in docs/cc5_port_plan.md:48 and LICENSES.md:28. Everything else holds.

INGEST-14 — PARTLY — severity P3 (reviewer said P3)
evidence: docs/CYCLE_LEARNINGS.md:65 "Never waste a 2-minute skin bake … until the `< 1.5 s` pre-render gate passes (`moppet.eval.feature_pinmap` + `moppet.eval.ear_pinmap`)".
correction: These are documented manual agent tools, so deleting them needs a docs change or a decision to keep them. "Cannot run anyway" is overstated: missing bare-silhouette files only turn off the silhouette IoU. The real limit is feature_pinmap.py:219, which only looks at "03-01-front-head", "03-02-45-degree-head" and "03-03-profile-head". The body_front render and render_passes.py claims hold.

Additional

(a) When CPU-fallback maps get written under the Marigold file names. The cache check runs first, so all of this applies only when one of normal.npy, iid_albedo.npy or iid_roughness.npy is missing in `00_ingest/<sanitised stem>/` and the view kind is front, 3q or profile (left/right) or back. In that case the fallback is written under the same three names (ingest.py:537-539) when any of these holds:
- use_gpu_marigold is False (CLI `--cpu-only`, or MCP `use_gpu_marigold=False`);
- `torch.cuda.is_available()` is False;
- any exception in the try block: torch or diffusers fails to import; GpuGuard raises because the ComfyUI queue has running or pending jobs, or free VRAM is under 6144 MiB (this counts the resident DINOv2-large matte); find_marigold_model or from_pretrained fails; inference runs out of memory.

Can a later run tell them apart? No. audit.json is rewritten whole on every ingest, and its warnings come only from the current run. The cache branch adds no warning, and there is no sidecar file. Nothing in the code inspects the arrays. The only trace is the first run's audit.json until the next ingest overwrites it.

Is fail_fast the default everywhere? Yes:
- run_ingest:428, run_stage:94, build:178 and GpuGuard:96 all default to "fail_fast".
- CLI `build` defaults `--gpu-policy` to "fail_fast"; CLI `refine` (cli.py:123) passes no policy.
- The MCP tools moppet_ingest and moppet_build have no gpu_policy parameter at all, so MCP is always fail_fast.

(b) Readers of the four files and the resolution each finally uses (src, blender and eval; Workbench/src has none):
- normal.npy:
  - refine_face.py:1177 loads it; :504 resizes it to the raster size (256, or 320 with bare silhouettes; long side). Used on the default path, w_normal=1.2.
  - score.py:288 → :141 resizes it to the 640-wide render, front view only.
  - Nothing reads it for back views.
- iid_albedo.npy: bake_skin_pbr.py:726 → `ratio_delight_image`, used at the photo's full resolution, element-wise (:74), then blurred with σ=28 at full resolution.
- iid_roughness.npy: bake_skin_pbr.py:727 → :412 `cv2.remap` with u,v in full-resolution pixels.
- gabor_hair.npz:
  - hair_gabor_conformed.py:151 reads only `part_score`, at full resolution, against the full-resolution hair.png and K.
  - hair_3dgstrands.py:334-335 reads `tangent` and `confidence`, but nothing in the pipeline reaches that module.
  - No code reads `coherence`.

So "every reader downsizes" is refuted for the bake (albedo and roughness) and for part_score. It holds only for normals. The bake does not tolerate 768-px albedo or roughness as the code stands: the albedo raises a broadcast error and the roughness is sampled misaligned (the out-of-range part reads as 0). It does tolerate them once each map is resized on load to (iw, ih) with INTER_LINEAR. That gives the same result as today, because the stored maps are themselves bilinear upsamples, apart from float16 rounding.

(c) Yes. `crop_norm` crops each mask to its own bounding box and resizes it independently to 256×256 (INTER_NEAREST) before the IoU, which removes scale, translation and aspect error. The value is written only to metrics.json (`silhouette_iou_front/tq/profile`) and feeds no threshold: score.py's gate checks only bones ≥ 20, morphs ≥ 50 and the hair-triangle budget. The only silhouette threshold, `tier_a.silhouette_iou_min: 0.995`, is applied by eval/run_all.py:99 to values from eval/tier_a.py:35-38 and run_all.py:75-76, which are pixel-aligned at a 2048 long edge.

(d) Two concrete view lists where the render camera and the reference differ.
- Example 1: `03-01-front.png` and `03-07-front-smiling.png`.
  - The second name is classified "front", because "smile" is not a substring of "smiling".
  - refine_face drops it by the token "smil" (:1044), so cameras.json has only 03-01 and the render uses 03-01's camera.
  - score.py does not filter "smil" and keeps the last view in order, so front_ref is 03-07-front-smiling.
- Example 2: `a-front.png` (MediaPipe hit → method `pnp_landmarks`) and `b-front.png` (no face detected → `canonical_portrait`).
  - The Blender rule keeps a, because prev is pnp and c is not.
  - score.py keeps b.

Further defects:
1. ingest.py:465 `v_dir = out_path / re.sub(r"[^a-zA-Z0-9_-]+", "_", img_file.stem)`. Same-stem files (`front.png` and `front.jpg`) or names that sanitise alike share one folder, so the second view reuses the first view's Marigold cache (:530) and overwrites its masks and landmarks. Fix: make v_dir unique (add a suffix or hash on collision) and warn.
2. eval/tier_a.py:39 `lp = c.get("landmarks_path") or str(run/f"00_ingest/{name}/landmarks.npy")`. cameras.json entries never contain `landmarks_path` (refine_face.py:1148-1162), and ingest writes to the sanitised folder name, so views whose names contain spaces or other special characters lose landmark_px. Fix: use `Path(c["masks_dir"]).parent / "landmarks.npy"`, as bake_skin_pbr.py:778 does.
