<!-- Unedited report of a read-only audit subagent, 2026-12-11, against commit f8b84fc. Claims are checked before use; see ../audit_findings.md. -->
# Moppet read-only audit: renderers and provenance

**Roots.** `CB` = `C:\Users\Public\Documents\Github\model-workflow\claude-moppet`, `REF` = `C:\Users\Public\Documents\Github\model-workflow\research_refs`. All `path:line` citations are relative to `CB` unless prefixed `REF/`.

**Method.** Code reading plus read-only greps and inline AST/shingle comparisons. Nothing was executed: no tests, Blender, GPU or compile. Statements about Blender defaults or runtime behaviour are marked UNVERIFIED.

**Four findings that change the baseline plan**

1. **The Track 1/2/3 drivers are not in the repo.** No in-repo code launches `render_studio_hair_cycles.py` or `render_studio_bare_cams.py`, and no non-test code calls the Bishop functions. `opac_lo` appears in no `.py`/`.cu` file, only in `HAIR_ENGINE_V3_HANDOFF.md:103,106`. The handoff places the drivers under `out/hair_v3_engine/...` (`HAIR_ENGINE_V3_HANDOFF.md:96-97`), which is not tracked.
2. **The clean-room claim is false for `src/moppet/hair/scalp_rectified_flow.py`.** It contains adapted SAFE-Hair code and an adapted any-hair Alembic writer (section 11).
3. **Premise correction on licences.** any-hair is Apache-2.0 (`REF/any-hair/LICENSE:1-3`, copyright DSH Studio at `:188`). SAFE-Hair's code declares Apache-2.0 (`REF/SAFE-Hair/SAFE-Hair/pyproject.toml:7`); only its checkpoint is non-commercial (`REF/SAFE-Hair/README.md:119`), and there is no LICENSE file. GaussianHaircut is CC BY-NC-SA plus the Inria licence (`REF/GaussianHaircut/LICENSE.md:1`, `REF/GaussianHaircut/ext/diff_gaussian_rasterization_hair/LICENSE.md:1-11`). Im2Haircut is CC BY-NC-SA (`REF/Im2Haircut/README.md:82-84`).
4. **Stale test claim.** The handoff says 176 passed (`HAIR_ENGINE_V3_HANDOFF.md:6`); `.scratch/unit_baseline.log` (tail) shows 168 passed, 8 skipped.

---

## PART A — Renderers

### 1. Entry points, input contract, outputs, headless launch

**Launch mechanism (all Blender scripts).** `run_blender_script(script_name, config, work_dir)` writes `<work_dir>/_<stem>_in.json` and runs `blender -b [--factory-startup] --python-exit-code 1 --python <script> -- <in.json> <out.json>` (`src/moppet/core/blender_runner.py:47-64`). Default timeout is 300 s (`:32`).
- Blender is found via `MOPPET_BLENDER`/`BLENDER_BIN`, then PATH, then the reverse-sorted `C:\Program Files\Blender Foundation\Blender */blender.exe` (`src/moppet/core/paths.py:28-51`). The version is not pinned.

**Track 1 — `blender/render_studio_hair_cycles.py`**
- argv is `-- cfg.json [out.json]` (`:147-149`).
- Required cfg keys: `out_dir` (`:150`), `studio_cfg_json` (`:154`), `in_blend` (`:155`), `strands_npz` (`:205`), `hair_material.{root,mid,tip}_rgb_lin` (`:222-224`).
- Optional cfg keys:
  - `use_point_color` (`:207`); `hair_material.*` (`:210-231`, `:292`, `:303`, `:322`, `:327`).
  - `beard_strands_npz`/`beard_material` (`:239-243`); `root_cap_npz` with `verts,faces,alpha` (`:271-275`).
  - `samples`=64 (`:316`), `max_bounces`=32 (`:317`), `transmission_bounces`=32 (`:320`), `transparent_max_bounces`=32 (`:321`).
  - `hair_light_gains{front,side,back,top}` (`:394`, `:410-413`), `out_blend` (`:487`), `res`=768 (`:490`), `extra_views` (`:492`), `view_names` (`:494`), `prefix` (`:495`).
  - `animated_strands_npy`/`animated_view` (`:498-500`); `turntable_angles_deg`/`turntable_elev_deg` (`:522-531`).
- NPZ keys: `strands` (N,P,3) world metres (`:206`), `strand_rgb_lin` (`:207`), `strand_radius_scale` (`:208`). No in-repo producer exists for `strand_radius_scale`, `root_cap_npz`, `hair_light_gains` or `studio_cfg_json`.
- Studio cfg keys read: `head_center`, `z_chin` (`:162-163`), skin grade (`:166-183`), tee (`:195-201`), `world_cam_rgb` (`:354`), light scales (`:367-368`), rig flags (`:440-450`), `view_pose` (`:466`), `views` (`:491`).
- Outputs:
  - Beauty `{prefix}_{view}.png` (`:556`): PNG RGB 8-bit, display-referred AgX (`:337-343`).
  - Mask `{prefix}_mask_{view}.png` (`:597`): BW 8-bit, Raw view (`:589-590`).
  - Out JSON `{"rendered", "backend"}` (`:603-604`).
- Animation and turntable modes return before the mask pass, so they produce no masks (`:520`, `:549`). They also skip any frame whose PNG already exists and is over 1 KB (`:508`, `:541`), so stale frames are silently reused.
- The docstring says "16-bounce" (`:6`); the code default is 32 (`:317`).

**`blender/render_studio_bald.py`** — the only renderer with an in-repo caller: `run_studio_bald_pass` (`src/moppet/eval/studio_bald.py:95,346,358,391`), exposed as CLI `moppet studio-bald` with res 768, samples 64 (`src/moppet/cli.py:310-326`).
- cfg keys: `in_blend`, `out_dir`, `head_center`, `z_chin`, `res`, `samples`, `views`, plus lookdev (`src/moppet/eval/studio_bald.py:318-327`).
- Outputs: `bare_{view}.png` 8-bit AgX (`blender/render_studio_bald.py:434`, `:261-267`); `bare_depth_{view}.npy` float32 View-Z (`:506`); `bare_objid_{view}.npy` uint8 (`:508-509`).
- Extra modes: `light_basis` writes scene-linear `.npy` plus a 16-bit AgX LUT (`:387-425`); `torso_scan` (`:488-499`).

**`blender/render_studio_bare_cams.py`** — cfg keys `cameras[{name,K,R,t,width,height,pose_view?}]` (`:181-189`), `res`=512 (`:180`), `samples`=24 (`:79`), `render_depth` (`:197`). Outputs `{prefix}_{name}.png` and `{prefix}_{name}_depth.npy` (float32, flipped to top-left, background 1e6; `:233-237`).

**Track 2 — library functions only, no CLI.** The chain is:
- `strands_to_cylindrical_gaussians(strands (N,P,3), …)` (`src/moppet/hair/gaussian_hair.py:186-240`)
- `project_cylindrical_gaussians(cyl, K, R, t, W, H)` (`:243-320`)
- `compute_gaussian_hair_scattering(...)` (`:397-496`)
- `rasterize_cylindrical_hair(xy, depth, conic, rgb, opac, radius_px, bg_rgb (H,W,3), head_depth (H,W), head_margin, depth_tau)`, returning `(rgb (H,W,3), alpha (H,W))` float32 (`:774-796`)

The renderer writes no image file. The only writer is `export_gaussian_hair_ply`: binary little-endian, 17 float32 properties, DC colour from sRGB, logit opacity, log scales, wxyz quaternion (`:881-977`).

The only in-repo callers are two guide-fitting loops: `sculpt_guides_differentiable_v3` (`src/moppet/hair/hair_engine_v3.py:1012-1332`) and `sculpt_bspline_guides_5pass` (`src/moppet/hair/bspline_backbone.py:589+`). Neither is called by any test.

**Track 3 — library functions only.** `strands_to_bishop_coupled_gaussians` (`src/moppet/hair/hybrid_coupling.py:95-171`) and `project_bishop_coupled_gaussians` (`:174-247`) are called only from `tests/unit/test_hair_v2_backbone_hybrid_motion.py:88-100`. There is no render loop. The `.cbhair` v2 file is gzip of magic `CBH2`, a JSON header and float16 arrays (`src/moppet/hair/hybrid_coupling.py:284-354`).

**`moppet build … --to hair`** runs the legacy hair-card stage `run_hair_stage` (`src/moppet/pipeline.py:24,131-138`), not the three tracks.

### 2. Camera model

- **Record format.** `{K 3x3, R, t (OpenCV world→camera), width, height}`, taken from `02_face/cameras.json` with the Back view replaced by `03_skin/back_cam_calibrated.json` (`src/moppet/eval/studio_bald.py:184,224-266`).
- **Blender mapping** (`apply_opencv_camera`, `blender/render_studio_bald.py:68-90`):
  - c2w = `R^T·diag(1,-1,-1)` (`:73-79`).
  - Sensor fit HORIZONTAL, 36 mm, `lens = fx·36/iw` (`:81-83`). `fy` is ignored.
  - `shift_x=(iw/2−cx)/iw`, `shift_y=(cy−ih/2)/iw` (`:84-85`); clip 0.05–50 m (`:86`).
  - Resolution `res × max(64, round(res·ih/iw))` (`:88-90`).
  - Arrays read back from Blender are flipped to top-left origin (`:422`, `:486`; `blender/render_studio_bare_cams.py:234`).
- **Gaussian mapping.** `u=fx·x/z+cx`, `v=fy·y/z+cy` (`src/moppet/hair/gaussian_hair.py:265-275`; duplicated at `src/moppet/hair/hybrid_coupling.py:190-199`; numpy copy at `src/moppet/hair/canonical_scalp.py:485-497`).
  - K is rescaled by plain multiplication (`src/moppet/hair/hair_engine_v3.py:1071-1075`).
  - Pixels are sampled at integer coordinates (`src/moppet/hair/gaussian_hair_cuda.cu:138-139`; `src/moppet/hair/gaussian_hair.py:714-718`); origin top-left, v down.
- **Shared definition?** No. The tracks share the JSON record but each re-derives the projection; there is no common camera module. Two demonstrable inconsistencies:
  - Half a pixel: Blender treats `cx=iw/2` as the image centre (pixel centres at +0.5); the rasterizer treats integer coordinates as pixel centres. Inferred from code, not measured. It also affects the Cycles depth buffer used as the occluder.
  - Blender forces square pixels from `fx`; the Gaussian path uses `fy` and a separately rounded height.
- **Crop.** No crop or "head crop" exists in any renderer.
- **Resolution.** Cycles hair 768 default; bald 768; sculpt loops 512 (`src/moppet/hair/hair_engine_v3.py:992`) and 384 (`src/moppet/hair/bspline_backbone.py:568`). The camera wiring for final Track 2/3 renders is in the missing drivers: UNVERIFIED.
- **World axes.** Z up; the turntable at az=0 puts the camera at −Y (`blender/render_studio_hair_cycles.py:532-534`).

### 3. Cycles specifics

**Engine, device, sampling** (`enable_cycles_gpu`, `blender/render_studio_bald.py:38-65`)
- Tries OPTIX, then CUDA, then silently falls back to CPU. The backend string is reported in the out JSON.
- `use_denoising=True` (`:51`, `:64`); the denoiser type is never set.
- `use_persistent_data=True` on the GPU path only (`:56`).
- Hair samples default 64 (`blender/render_studio_hair_cycles.py:316`).

**Bounces and clamps (hair script)**
- Total 32, diffuse 8, glossy 8, transmission 32, transparent 32 (`blender/render_studio_hair_cycles.py:317-321`).
- Volume bounces are never set.
- `sample_clamp_indirect=8.0` (`:333`); direct clamp never set.
- On the CPU fallback path the base bounce values are not set at all (`blender/render_studio_bald.py:61-65`).

**Inherited settings (important).** Every script calls `open_mainfile(in_blend)` (`blender/render_studio_hair_cycles.py:155`). The .blend chain goes back to the user-supplied `--source-blend` (`blender/build_base_hd.py:476`; `README.md:26`). Anything not set explicitly is therefore inherited from an untracked file: adaptive sampling and its threshold, pixel filter, denoiser type, seed, volume bounces, display device.
- Adaptive sampling is turned off only in `light_basis` mode (`blender/render_studio_bald.py:401`).
- The pixel filter is forced to BOX 0.01 only in the bald depth/ID pass (`:469-470`).

**Film.** `film_transparent=False` (`blender/render_studio_hair_cycles.py:336`), so the beauty has no alpha.

**Curves.** Native `hair_curves` object (`blender/render_studio_hair_cycles.py:44-46`); shape default `THICK`, subdivisions 3 (`:322-332`).

**Radius.** POINT float attribute `radius`: `root·(1−t^1.55)+tip·t^1.55`, defaults 0.105 mm and 0.042 mm, optionally × `clip(strand_radius_scale, 0.08, 2.5)` (`blender/render_studio_hair_cycles.py:48-60`).

**Hair BSDF** (`blender/render_studio_hair_cycles.py:98-143`)
- `ShaderNodeBsdfHairPrincipled`, `parametrization="COLOR"`, `model="CHIANG"` (`:98-101`).
- Roughness 0.25, Radial 0.34, Coat 0.06, IOR 1.55, Offset 2° (`:134-138`).
- Random Roughness is fixed at 0.08; main never passes it (`:139-140`, `:220-233`).
- No MELANIN mode exists; it is only a plan (`HAIR_ENGINE_V3_HANDOFF.md:105`).

**Per-point colour path.** NPZ `strand_rgb_lin` → POINT `FLOAT_COLOR` attribute `hair_color`, clipped to 0.01–0.995 after `color_scale` (`blender/render_studio_hair_cycles.py:61-69`) → Attribute node → Hue/Saturation node whose Value is `HairInfo.Random` mapped to 1±`random_color` → BSDF Color (`:113-132`). Without the attribute it uses a root/mid/tip ramp on `Intercept` (`:118-128`).
- The baker derives that colour from reference photos with `pow(x, 2.2)`, gamut clip, root shade, layer gain, per-strand noise, and a luminance exponent of 0.78 (`src/moppet/hair/hair_engine_v3.py:1698`, `:1753-1782`).

**Lights.** Seven AREA lights (shape unset), positioned as offsets from `head_center` and aimed at it (`blender/render_studio_hair_cycles.py:369-388`). Energy is multiplied by `light_energy_scale` and the per-light `light_scale`.

| Light | Offset | Energy | Size |
|---|---|---|---|
| Key | (0.60, −0.95, 0.42) | 14.8 | 0.95 |
| Fill | (−0.75, −0.80, 0.15) | 9.8 | 1.25 |
| SideKeyR | (−0.95, 0.05, 0.35) | 9.2 | 1.05 |
| Clamshell | (−0.10, −1.10, −0.20) | 2.0 | 1.30 |
| Top | (0, −0.05, 0.92) | 16.8 | 1.05 |
| BackKeyL | (0.65, 0.95, 0.42) | 39.0 | 1.05 |
| BackKeyR | (−0.65, 0.95, 0.38) | 37.0 | 1.10 |

- Per view: the rig mirrors in X when the camera x > 0.15, or yaw-follows the camera; `view_light_gain` scales energy (`blender/render_studio_hair_cycles.py:437-462`).
- Light linking happens only if `hair_light_gains` is set. The seven lights are then restricted to a body collection and eight extra `Hair_*` lights to a hair collection (`:394-435`). The hair lights ignore the solved per-light `light_scale` (`:426`).

**World.** Camera rays see `world_cam_rgb` (default 0.145, 0.139, 0.145) at strength 1; all other rays see (0.28, 0.28, 0.30) at strength 0.38 (`blender/render_studio_hair_cycles.py:346-363`).

**Colour management.** View transform AgX, look None, exposure 0, gamma 1 (`blender/render_studio_hair_cycles.py:337-340`). Display device is not set.

**Mask** (`blender/render_studio_hair_cycles.py:562-601`)
- A second render with a view-layer material override: emission = `COMPARE(Object Index, 5.0, eps 0.25)` (`:563-575`, `:591`).
- Black world (`:578-584`), 4 samples, no denoise, 0 bounces, Raw, BW (`:586-590`).
- Not an AOV or Cryptomatte, and no threshold is applied.
- Hair and root cap have index 5 (`:235`, `:312`); beard has index 6 and is excluded (`:267`).
- The override discards the root cap's alpha fade, so the cap is counted as solid hair.
- It is a visible-hair coverage estimate, not an "exact alpha".
- Lights are not hidden and the pixel filter is not forced, unlike the bald pass (`blender/render_studio_bald.py:464-470`).
- `materials.new(...).node_tree` is used without `use_nodes=True` (`blender/render_studio_hair_cycles.py:563-564`); UNVERIFIED that this works before Blender 5.x.

**Parity gaps against the "identical rig" docstrings.** Only `render_studio_bald.py` handles `key_dir`, `sss_radius`, `roughness_scale` and `brow_rgb` (`blender/render_studio_bald.py:218-233,243-245,297-298`). The hair and bare-cams scripts hard-code the key offset (`blender/render_studio_hair_cycles.py:369`; `blender/render_studio_bare_cams.py:116`). bare_cams also matches skin materials by more name tokens (`blender/render_studio_bare_cams.py:51` versus `blender/render_studio_hair_cycles.py:176`) and does not force a BOX filter for depth.

### 4. Gaussian track

**Segment to Gaussian** (`src/moppet/hair/gaussian_hair.py:208-240`)
- Mean = segment midpoint (`:210`); tangent = normalised segment (`:213-214`).
- `s_len = 0.58·|seg|`, clamped to 0.06–12 mm (`:224`).
- `s_rad` tapers 0.55 mm → 0.18 mm with exponent 1.35, × optional `radius_mult`, clamped 0.06–3.0 mm (`:220-223`).
- `Σ = s_r²·I + (s_l²−s_r²)·t tᵀ` (`:226-230`).
- The sculpt loop overrides these: `length_scale=0.64`, radii 1.45/0.85 mm × a 1.45/1.15/0.95 schedule (`src/moppet/hair/hair_engine_v3.py:995-996,1158-1164`).

**Projection** (`src/moppet/hair/gaussian_hair.py:267-320`)
- EWA with the 2×3 perspective Jacobian in closed form; +0.22 px² added on the diagonal (`:283-295`).
- z clamped at 0.05 m (`:269`); conic from the inverse with det ≥ 1e-5 (`:297-299`).
- Radius = `ceil(3.35·sqrt(λmax))`, clamped to 1–36 px (`:306-310`). Cull if z ≤ 0.08 or off-screen (`:311-318`).
- Also returns a unit 2D tangent (`:302-303`).

**Binning and sort**
- 16×16 tiles (`src/moppet/hair/gaussian_hair_cuda.cu:12-14`); per-Gaussian tile count (`:17-43`).
- int64 key = `(tile<<31) | float-bits(z)` (`:73-78`). The comment says `<<32` (`:45-48`).
- Sorted with `torch.sort`, which is not stable (`src/moppet/hair/gaussian_hair.py:578`); tile ranges at `src/moppet/hair/gaussian_hair_cuda.cu:86-106`.

**Compositing** (`src/moppet/hair/gaussian_hair_cuda.cu:181-209`)
- Front to back. Skip if `power>0` or `<−14` (`:188`).
- `alpha_raw = opac·G·vis_h`; skip if < 1/255 (`:194-195`); ceiling 0.99 (`:197`).
- Terminate the pixel when `T·(1−α) < 1e-4` (`:199-202`); the tile exits early when all threads are done (`:162`).
- Output `C + T·bg` with a per-pixel background image, and `alpha = 1−T` (`:214-219`).

**Opacity floor/ceiling.** Only the 1/255 skip and the 0.99 clamp. No `opac_lo` exists in code. In-repo opacity is one scalar: `sigmoid(log_opac)·(1−0.14·t)`, initial value 0.95 (`src/moppet/hair/hair_engine_v3.py:1126,1166`).

**Head occlusion.** `vis_h = sigmoid((head_depth + head_margin − z)/depth_tau)`, with a hard skip when `z > head_depth + margin + 8·tau` (`src/moppet/hair/gaussian_hair_cuda.cu:141,183,191-193`).
- Defaults 2.0 mm and 1.2 mm (`src/moppet/hair/gaussian_hair.py:784-785`); sculpt uses 2.2 mm and 3.2 mm (`src/moppet/hair/hair_engine_v3.py:1188`).
- `head_depth` is the Cycles View-Z `.npy`, nearest-resized (`src/moppet/hair/hair_engine_v3.py:1081`); 10.0 if absent (`:1083`).

**Shading** (`src/moppet/hair/gaussian_hair.py:397-496`)
- One colour per Gaussian per view.
- Three fixed world-space directional lights plus ambient (`:336-355`). This rig is independent of the Cycles rig.
- Lobes: R (`:466`, `:471`, `:481`), TRT (`:467`, `:472`, `:482`), TT (`:468`, `:473`, `:483`). Diffuse/local-scatter term (`:486-487`). Schlick Fresnel with F0 0.0465 (`:434`, `:463`).
- Tone map `x/(1+0.18x)` then sRGB encode (`:491-495`).
- Compositing therefore happens in display-referred space over the 8-bit AgX bare render (`src/moppet/hair/hair_engine_v3.py:1077,1184-1188`).

**Dual-scattering voxels**
- Density grid: resolution 56 or 64, 3³ box blur (`src/moppet/hair/shade_micro_model.py:86-111`).
- Ray march: 12 steps to 0.22 m (`src/moppet/hair/gaussian_hair.py:382-391`).
- `T_dir = exp(−σ·τ)`, `T_ms = exp(−0.28·σ·τ)` (`src/moppet/hair/shade_micro_model.py:157-159`).
- Not used in the in-repo fitting: the transmittance arguments are never passed (`src/moppet/hair/hair_engine_v3.py:1183-1185`). The only other caller is the Track 3 cache (`src/moppet/hair/hybrid_coupling.py:268`).

**What is optimised, in repo.** Only B-spline guide control deltas (2,048 guides × 8 control points, root pinned) plus one opacity scalar (`src/moppet/hair/hair_engine_v3.py:1037,1126-1130`). Per-Gaussian colour, opacity and radius fitting is not in the repo.
- Loss (`src/moppet/hair/hair_engine_v3.py:1291-1306`): 3.8·silhouette (soft IoU + edge-weighted L1 + recall, `:1199-1205`) + 7.5·skin bleed + 1.65·air bleed + 0.75·masked RGB L1 against the reference photo (`:1212`) + 0.95·Gabor orientation (`:1214-1226`) + geometric priors (`:1242-1289`).
- SSIM is advertised (`src/moppet/hair/hair_engine_v3.py:22`) and imported (`:62`) but never used.
- Optimiser: Adam, lr 0.0026 (controls) and 0.015 (opacity), cosine to 0.12×, 360 iterations at 512 px (`src/moppet/hair/hair_engine_v3.py:992-994,1127-1131`). Grad clip 0.25, displacement clamp ±85 mm (`:1308`, `:1313`).
- The best iterate is picked by thresholded IoU on the training views (`src/moppet/hair/hair_engine_v3.py:1319-1323`).
- The config `seed` field is never read (`src/moppet/hair/hair_engine_v3.py:1002`).
- Older loop: 384 px, 310 iterations, lr 0.0022 (`src/moppet/hair/bspline_backbone.py:566-575,720-724`).

**Kernel build and load.** Not CuPy and not a torch extension.
- `nvcc -O3 -arch=sm_XY --shared`, run through MSVC `vcvars64.bat` on Windows (`src/moppet/hair/gaussian_hair.py:55-67,113-129`).
- Cached in `~/.cache/moppet_cuda` or `MOPPET_CUDA_CACHE`, keyed by arch and source hash only (`:104-110`).
- Loaded with `ctypes.CDLL`; raw `data_ptr()` on the current torch CUDA stream (`:137`, `:535-544`).
- Toolchain needed: CUDA Toolkit (nvcc), MSVC 2022, CUDA-enabled PyTorch.
- If nvcc or MSVC is missing or the compile fails, it returns None (`:100-102`, `:114-116`, `:130-135`) and the code silently uses a per-Gaussian Python loop (`:789-796`, `:726`).
- The source uses `__declspec(dllexport)` (`src/moppet/hair/gaussian_hair_cuda.cu:390`); the Linux branch (`src/moppet/hair/gaussian_hair.py:124-129`) would likely fail to compile and take that fallback. Inferred, UNVERIFIED.

**Backward and gradient check**
- The backward pass is hand-written CUDA (`src/moppet/hair/gaussian_hair_cuda.cu:224-386`): reverse traversal, `atomicAdd` into xy, conic, rgb, opac and depth (depth only through the sigmoid, `:378-381`), plus a background gradient (`:284-286`).
- There is no finite-difference `gradcheck` anywhere. The only check compares CUDA against the torch reference on 18 Gaussians at 32×32: forward tolerance 1e-5, gradients 1e-3, CUDA only (`tests/unit/test_gaussian_hair.py:97-107`).
- The "exact reference" does not match CUDA after saturation. CUDA stops the pixel (`src/moppet/hair/gaussian_hair_cuda.cu:199-202`); the reference drops that one Gaussian and keeps blending later ones (`src/moppet/hair/gaussian_hair.py:755-759`). Whether the test reaches saturation is UNVERIFIED.

### 5. Bishop track

- **Frames.** Parallel transport by minimum-arc quaternions: first frame rotates e3 onto the first tangent, then `q_s = dq(t_{s−1}→t_s)·q_{s−1}` (`src/moppet/hair/admm_cosserat_rod.py:147-163`; antiparallel fallback `:134-144`). `d1 = q·e1` re-orthogonalised against the tangent; `d2 = t×d1` (`src/moppet/hair/hybrid_coupling.py:128-141`).
- **Ribbon width.** Base radius tapers 0.48 mm → 0.18 mm (`src/moppet/hair/hybrid_coupling.py:100-101,145`). `s_r1 = r·sqrt(1.32)·(1+0.25·strain)`, `s_r2 = r/sqrt(1.32)`, `s_len = 0.62·|seg|` up to 14 mm (`:102-108`, `:155-158`).
- **Strain coupling.** Per guide segment, the mean over four scalp-nearest neighbours of `clamp((d_cur−d_rest)/max(d_rest, 3.5 mm), 0, 1)` (`src/moppet/hair/hybrid_coupling.py:59-92`). It only widens `s_r1`. The "opacity feathering" in the docstring (`:12`) is not implemented in this module.
- **Difference from Track 2.** Only the covariance: three axes instead of two (`src/moppet/hair/hybrid_coupling.py:218-224`). The projection formulas and the rasterizer are the same (`:188`); there is no Track 3 compositing code.
- **Strand count.** "64K" appears only in docs (`HAIR_ENGINE_V3_HANDOFF.md:65,68`), not in code.
- **Transmittance cache.** EMA 0.65 (`src/moppet/hair/hybrid_coupling.py:250-277`); no caller.

### 6. Determinism

**Seeds set**
- numpy `default_rng` with default seed 2026 for follicles, guides, strand expansion and albedo noise (`src/moppet/hair/hair_engine_v3.py:793,801,1372,1395,1772`; `src/moppet/hair/bspline_backbone.py:338,403,947,965`; `src/moppet/hair/facial_hair.py:210`; `src/moppet/hair/hair_mesh.py:225,541`). A hard-coded 2026 at `src/moppet/hair/canonical_scalp.py:1424`.
- `torch.manual_seed` only in `src/moppet/hair/shade_micro_model.py:368` (with a seeded generator at `:388-389`) and `src/moppet/hair/motion_micro_model.py:267`.

**Seeds not set**
- No torch seed in either sculpt loop.
- `train` in `src/moppet/hair/motion_v2.py` seeds numpy only (`:548`); model initialisation and `randn_like` are unseeded (`:574`).
- Unseeded `torch.randn` in `src/moppet/hair/scalp_rectified_flow.py:378,483`.
- Marigold pipelines run without a generator (`src/moppet/stages/ingest.py:306,322`).
- Blender: no `cycles.seed` or `use_animated_seed` anywhere under `blender/`; both are inherited.

**Flags.** No `cudnn.deterministic`, `cudnn.benchmark`, `use_deterministic_algorithms` or `PYTHONHASHSEED` anywhere in the repo.

**Other sources**
- `atomicAdd` float accumulation order in the backward pass (`src/moppet/hair/gaussian_hair_cuda.cu:354-380`).
- Unstable `torch.sort` on equal keys (`src/moppet/hair/gaussian_hair.py:578`).
- CUDA `grid_sample` backward (`src/moppet/hair/hair_engine_v3.py:1219-1222`).
- Silent OptiX/CUDA/CPU device fallback with the denoiser on.
- Resume-by-file-existence in animation/turntable mode.
- Compiled-kernel cache keyed without the toolchain version.

Time is used only for metrics, and the one `set()` is harmless (`src/moppet/hair/hair_engine_v3.py:266`).

### 7. Hair-mask thresholds inside the renderers

- **Cycles.** None. The mask is fractional coverage from the object-index pass (section 3).
- **Bald pass.** Object ID is rounded to uint8 with background mapped to 0 (`blender/render_studio_bald.py:508`); foreground = depth < 1e5 (`:510`).
- **Gaussian rasterizer.** Returns continuous `1−T`; the only cutoffs are the per-splat 1/255 and 0.99.
- **Fitting loops.**
  - Monitoring and best-iterate selection binarise `alpha_pred > 0.35` against `hair_mask > 0.50`, and `skin_mask > 0.5` for bleed (`src/moppet/hair/hair_engine_v3.py:1229-1232`; `src/moppet/hair/bspline_backbone.py:821-824`).
  - Reference-mask thresholds: `> 0.40` for the edge band (`src/moppet/hair/hair_engine_v3.py:1086`), `> 0.65` for colour sampling (`:1099`), `> 0.65`/`> 0.55` eroded for baking (`:1667-1669`, `:1699-1701`).
  - Depth background is anything `> 8.5` (`src/moppet/hair/hair_engine_v3.py:1223`).
- **Bishop.** None.

---

## PART B — Dependencies and provenance

### 8. Third-party Python packages

Declared in `pyproject.toml:12-35`. Licences are from memory unless a repo file is cited.

| Package | Where / how imported | Declared | Licence |
|---|---|---|---|
| numpy, scipy | throughout; hard | core | BSD-3 |
| pillow | e.g. `src/moppet/eval/score.py:18`; hard | core | MIT-CMU (HPND) |
| opencv-python-headless (`cv2`) | all hair modules, e.g. `src/moppet/hair/gaussian_hair.py:38`; hard | core | Apache-2.0; wheels may bundle LGPL FFmpeg (UNVERIFIED) |
| pydantic | `src/moppet/schema.py:8`; hard | core | MIT |
| typer | `src/moppet/cli.py:8`; hard | core | MIT |
| mcp | `src/moppet/mcp_server.py:15-17` | core | MIT |
| rich | not imported in the audited folders | core, unused | MIT |
| torch | top-level in most of `src/moppet/hair/` (e.g. `gaussian_hair.py:40`) and `fit3d/` | extra `gpu` only — importing `moppet.hair` requires it | BSD-3; wheels carry NVIDIA-EULA CUDA libraries |
| trimesh | top-level `src/moppet/fit3d/full_sil_fit.py:17`, `hair_sil_fit.py:6` | extra only | MIT |
| diffusers | try-import, `src/moppet/stages/ingest.py:289,352` | extra | Apache-2.0 |
| transformers | `src/moppet/fit3d/cam_solve.py:43`, `src/moppet/stages/matte.py:22`, `src/moppet/eval/score.py:62` | extra | Apache-2.0 |
| accelerate | not imported | extra | Apache-2.0 |
| mediapipe | try-import in `src/` (e.g. `src/moppet/stages/ingest.py:419`); hard in `eval/solve_arkit_pose.py:26-28` | extra | Apache-2.0 |
| PyYAML (`yaml`) | top-level `src/moppet/aaa2027/profile.py:9`, `eval/check_thresholds.py:3`, `eval/run_all.py:4` | not declared | MIT |
| onnxruntime | try-import, `src/moppet/ingest/face_landmarks_v2.py:669,711`, `src/moppet/skin/pbr_synth.py:40`, `src/moppet/skin/uv_inpaint.py:288` | not declared | MIT |
| sam2 | try-import, `src/moppet/stages/ingest.py:264`; the hook then always returns None (`:267-268`) | not declared | Apache-2.0 (UNVERIFIED) |
| trellis | try-import, `src/moppet/stages/hair_volume.py:141` | not declared | MIT code; submodule licences UNVERIFIED |
| pytest, ruff | tests | dev | MIT |
| bpy, bmesh, mathutils, addon_utils | all `blender/*.py` | Blender runtime | GPL — not MIT-compatible; host only |
| MPFB2 add-on services | `blender/build_base_hd.py:498-500`, `src/moppet/priors/mpfb2_population.py:77-79` | Blender add-on | GPL code, CC0 assets (`LICENSES.md:4`) |

- Non-Python toolchain for Track 2: NVIDIA CUDA Toolkit and MSVC Build Tools, both proprietary (`src/moppet/hair/gaussian_hair.py:55-82`).
- Rust crate: no dependencies (`rust/moppet_core/Cargo.toml`).
- JS: imports `three/webgpu` and `three/tsl` (`web/moppet-materials-webgpu.js:19,45`); no three.js copy is in this repo.

### 9. Pretrained models, checkpoints and binary assets

| Asset | Referenced at | Source / licence | Hair dependence |
|---|---|---|---|
| `assets/face_landmarker.task` (3.76 MB, tracked) | `src/moppet/core/paths.py:105-111`, `src/moppet/fit3d/cam_solve.py:81`, `eval/solve_arkit_pose.py:55` | MediaPipe, Apache-2.0 (`LICENSES.md:5`) | indirect (cameras, chin landmark) |
| `facebook/dinov2-large` | `src/moppet/fit3d/cam_solve.py:45-47`, `src/moppet/stages/matte.py:14-26`; local only | Apache-2.0 (`LICENSES.md:6`) | indirect via cameras; effect on masks UNVERIFIED |
| `facebook/dinov2-small`, `google/siglip-base-patch16-224` | `src/moppet/eval/score.py:64-67`; local only | not in `LICENSES.md`; Apache-2.0 (UNVERIFIED) | eval only |
| Marigold normals v1.1 and IID-appearance v1.1 | `src/moppet/stages/ingest.py:301-320,362-374`, `src/moppet/core/paths.py:87-94` | weights "OpenRAIL-style — check" (`LICENSES.md:7`); IID not listed | face/skin only |
| SAM2 | `src/moppet/stages/ingest.py:259-270` | dead hook; no checkpoint is ever loaded | none |
| `microsoft/TRELLIS-image-large` | `src/moppet/stages/hair_volume.py:141-150`; opt-in, default off (`src/moppet/schema.py:265`) | `LICENSES.md:12` lists "TRELLIS.2" instead | legacy hair stage only |
| Pixal3D via local ComfyUI | `src/moppet/priors/run_pixal3d.py:46-51,251-292` | "MIT — Owner Approved", incorporates the DINOv3 licence (`LICENSES.md:13`) — a non-standard licence, UNVERIFIED | face prior; the hair flag `use_pixal3d_shell` (`src/moppet/schema.py:289`) is not consumed in `src/` |
| MoGe via local ComfyUI | `eval/moge_single.py:6-18` | MIT (`LICENSES.md:28`) | none |
| `facebook/wav2vec2-base-960h` | `src/moppet/anim/lipsync.py:591-596`; local only | not in `LICENSES.md`; UNVERIFIED | none |
| LaMa, YOLOX, RTMPose, upscaler (user-supplied) | `src/moppet/skin/uv_inpaint.py:253,288-299`, `src/moppet/ingest/face_landmarks_v2.py:622,664-716`, `src/moppet/skin/pbr_synth.py:38-56` | `LICENSES.md:33`; nothing bundled | none |
| `assets/scalp/canonical_scalp_{female,male}_v2.npz` and `*_10sample_prob.npz` (tracked) | not referenced by any `src/` code | embedded provenance: "10-sample 5-view 3D back-projected buzzcut average" with sample names. Docs say calibrated on images in `C:\Users\user\Desktop\buzzcuts`, including hash-named JPGs, "augmented with MiniMax H3" fills (`docs/hair_v2_orbital_scalp_and_motion_plan.md:28,56`). Source-image licences UNVERIFIED; not in `LICENSES.md` | yes — this is the hair scalp prior, tied to the 53,514-vertex MPFB2 HD topology |
| Self-trained `.pt` micro-models | `src/moppet/hair/shade_micro_model.py:555`, `src/moppet/hair/motion_micro_model.py:526`, `src/moppet/hair/motion_v2.py:791` | own outputs, not in the repo. `motion_v2.py:791` loads with `weights_only=False` (pickle) | yes |
| MiniMax H3 orbital frames | consumed by `src/moppet/stages/hair_gaussian_splats.py:1-16` | TEST ONLY (`LICENSES.md:26`) | legacy `gaussian_splats` mode only |

The three-track hair modules under `src/moppet/hair/` load no third-party weights.

### 10. LICENSES.md: claims and gaps

**Claims** (`LICENSES.md:1-33`): a table of components marked "as understood — confirm upstream". It covers MPFB2, MediaPipe, DINOv2-Large, Marigold normals, core Python libraries, Blender, "three.js (vendored r187)", several ComfyUI-cached models, a list of TEST ONLY or SKIPPED candidates, Vitruvian CC0, and the Rust crate. It states no Reallusion assets are used.

**Used by code or shipped in the repo but not covered**
- any-hair-derived code and SAFE-Hair-derived code (section 11).
- `assets/scalp/*.npz` provenance.
- `cbarbaby_brief.md` plus `cbarbaby_brief_files/` (75 tracked files): a saved CGAxis web page with its scripts, CSS and images.
- PyYAML, pydantic, typer, rich, mcp, pillow, diffusers, transformers, accelerate, onnxruntime.
- dinov2-small, SigLIP, wav2vec2, Marigold IID, TRELLIS v1.
- CUDA Toolkit and MSVC.
- The formula and constants taken from the non-commercial repos.
- The UE4/Karis shading constants (`src/moppet/hair/gaussian_hair.py:465,473`); whether from slides or engine source is UNVERIFIED.

**Other gaps**
- three.js is claimed "vendored" but is absent from the repo.
- There is no root `LICENSE` file and no copyright header in any source file; MIT is stated only in `pyproject.toml:11`.

### 11. Clean-room check

**Checks run** (against 228 reference code files)
- (a) Intersection of def/class names between `src/moppet/hair`, `stages/hair*`, the hair Blender scripts and all of `REF`.
- (b) Identical whitespace-normalised lines of 45+ characters.
- (c) Identifier-normalised runs of 3–4 consecutive lines, per repo; for the two non-commercial repos this covered all of `src/moppet`.
- (d) The same on the `.cu` file against the Inria `.cu` files.
- (e) Greps for copyright headers and for distinctive identifiers and constants.
- (f) Side-by-side reading of every flagged pair.

**Limits:** no AST or semantic clone detection, and `docs/` and `tests/` were not compared.

**Concrete overlaps found**

1. **SAFE-Hair → `src/moppet/hair/scalp_rectified_flow.py`.** The file header says "100% clean-room" (`:3`).
   - `_shift_2d` and `jump_flood_nearest_fill` (`:47-91`) match `REF/SAFE-Hair/SAFE-Hair/safe_hair/models/conditioning.py:18-52` statement for statement, with variables renamed; the two slice lines are byte-identical.
   - `coarse_latent_consistency_loss` (`:382-395`) matches `REF/SAFE-Hair/SAFE-Hair/safe_hair/losses.py:92-97`.
   - The UNet constructor lines (`:261-281`) mirror `REF/SAFE-Hair/SAFE-Hair/safe_hair/models/flow_net.py:30-54` (same parameter names and expressions).
   - The encoder forward and KL (`:473-487`) mirror `REF/SAFE-Hair/SAFE-Hair/safe_hair/models/field_ae.py:25-43`.
   - This is adaptation of Apache-2.0-declared code without attribution.
2. **any-hair → the same file's Alembic writer.** `_OgawaStaticWriter`, `_ue_geom_meta`, `_write_ue_curve_node` and `export_ue_groom_alembic` (`:806-996`) follow `REF/any-hair/addon/any_hair/core/ue_groom_export.py:60-178` method for method.
   - Same method names, same magic bytes and constants, same attribute order, same function name.
   - The application string has "AnyHair" replaced by "Moppet" (`:876` versus `REF/...ue_groom_export.py:129`).
   - Apache-2.0: distribution is allowed with attribution, which is missing.
3. **Non-commercial repos: one formula.** `where(csim<=0.9, 1−1.63·csim^5, 0.4−0.4·csim)` appears at `src/moppet/hair/hair_mesh.py:458`, `src/moppet/hair/hair_engine_v3.py:1420` and `src/moppet/hair/spectral_pca_prior.py:647`. It is the same expression as `REF/GaussianHaircut/src/scene/gaussian_model_strands.py:499` and `REF/Im2Haircut/trainers/trainer_single.py:72`.
   - Docs attribute it to reading that file at L480–501 (`docs/hair_4track_research_and_spec.md:45`).
   - The surrounding code differs. Whether the constants are printed in the HAAR paper is UNVERIFIED.
   - No other line-level or structural match to GaussianHaircut or Im2Haircut was found (check c returned 0 hits).
4. **Render configuration values.** THICK curves, 3 subdivisions, indirect clamp 8.0 and AgX coincide with `REF/SAFE-Hair/SAFE-Hair/scripts/render_blender.py:79-88`. The node code is written differently; only common API idioms match.

**CUDA rasterizer versus Inria `diff-gaussian-rasterization`**

No copied lines were found, and there is no Inria header. It is, however, the same published algorithm laid out the same way, with several identical identifiers and constants.

- **Same:**
  - `inside`/`done` setup and `__syncthreads_count(done)==BLOCK_SIZE` (`src/moppet/hair/gaussian_hair_cuda.cu:131,146,162` versus `REF/.../cuda_rasterizer/forward.cu:311-337`).
  - Batched shared-memory fetch.
  - `power>0` skip, `0.99`, `1/255`, `test_T<0.0001`, buffer names `final_T`/`n_contrib` (`:188-219` versus `forward.cu:361-396`).
  - Tile-range logic (`:86-106` versus `REF/.../cuda_rasterizer/rasterizer_impl.cu:116-138`).
  - Key layout (`:73-78` versus `rasterizer_impl.cu:102-104`).
  - Backward structure (`:347-377` versus `REF/.../cuda_rasterizer/backward.cu:502-558`).
- **Different:** no SH or covariance preprocessing in CUDA, struct-of-arrays shared memory, head-depth sigmoid and depth gradient, per-pixel background with gradient, alpha-output gradient, `<<31` key, torch sort, C ABI through ctypes.
- **Access:** the project's own docs record that the Inria-licensed `forward.cu` was "dissected" before this was written (`docs/hair_4track_research_and_spec.md:39`). That is not clean-room in the strict sense, even without copied lines.

### 12. Runtime network access

- **Three-track hair code.** None. The only side effects are subprocess calls to nvcc/cmd and writes to the home cache (`src/moppet/hair/gaussian_hair.py:107-129`).
- **Legacy hair stage.** `TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")` has no local-only flag and can download from Hugging Face (`src/moppet/stages/hair_volume.py:145`). It is off by default. The GPU guard polls `http://127.0.0.1:8188/queue`, localhost only (`src/moppet/core/gpu_guard.py:59-67`).
- **Upstream stages the hair inputs depend on.** Marigold `from_pretrained` has no local-only flag and falls back to the `prs-eth/...` Hugging Face id (`src/moppet/stages/ingest.py:301-320`; `src/moppet/core/paths.py:94`). All DINO, SigLIP and wav2vec2 loads are local-only. Pixal3D and MoGe go through a local ComfyUI HTTP API.
- **`src/moppet/priors/ref_align.py`** imports urllib (`:20-21`) but makes no calls; it only registers cloud backends, with `nano_banana` the default (`src/moppet/schema.py:287`).
- **Documented workflow outside the repo.** Hair reference images are produced by OpenAI `gpt-image-2.6-sunburst` through `/v1/images/edits`, behind a human approval gate (`docs/hair_gpt26_aligned_workflow_audit.md:34,50,53`). The fit targets are therefore not reproducible headlessly unless those images are frozen as inputs.

---

## Blocking or risky for an MIT clean-room release (most serious first)

1. **Unattributed derived code in `src/moppet/hair/scalp_rectified_flow.py`.** SAFE-Hair code (`:47-91`, `:261-281`, `:382-395`, `:473-487`) and the any-hair Ogawa writer (`:806-996`) sit in a file labelled "100% clean-room MIT". Both sources are Apache-2.0, so this is fixable with attribution or a rewrite, but the claim is false today. SAFE-Hair has no LICENSE file, only a pyproject declaration.
2. **The rasterizer was written with access to the Inria-licensed source.** `src/moppet/hair/gaussian_hair_cuda.cu` mirrors its structure, identifiers and constants, and `docs/hair_4track_research_and_spec.md:39` records the access. No copied lines were found; a strict clean-room claim is still not defensible without legal review or an independent rewrite.
3. **A formula with constants taken from non-commercial code.** The `1.63 / 0.9 / 0.4` blend at `src/moppet/hair/hair_mesh.py:458`, `src/moppet/hair/hair_engine_v3.py:1420` and `src/moppet/hair/spectral_pca_prior.py:647` is documented as read from GaussianHaircut source lines. Confirm it is published in the HAAR paper, or re-derive it.
4. **The baseline is not reproducible from this repo.** The Track 1/2/3 drivers, the per-Gaussian fit (`opac_lo`) and the producers of `strand_radius_scale`, `root_cap_npz` and `studio_cfg_json` are missing. Only the guide-sculpt loops exist, and no test covers them.
5. **Third-party web content is tracked.** `cbarbaby_brief.md` and `cbarbaby_brief_files/` (75 files of a CGAxis page with its scripts and images) cannot ship under MIT.
6. **Bundled scalp priors have undocumented provenance.** `assets/scalp/*.npz` were derived from private buzzcut reference images, possibly with MiniMax H3 fills (a TEST ONLY model). They are not in `LICENSES.md`.
7. **Licence hygiene.** No root LICENSE, no copyright notices, and `LICENSES.md` is incomplete and partly wrong (three.js "vendored", TRELLIS.2 versus the TRELLIS v1 id, missing packages and models). Undeclared or mis-scoped dependencies: PyYAML, torch and trimesh as hard imports, onnxruntime.
8. **Cycles output depends on an untracked source .blend, and nothing pins determinism.** Adaptive sampling, pixel filter, denoiser type, seed and display device are inherited; OptiX/CUDA/CPU fallback is silent; the Blender version is not pinned. On the Gaussian side there is no torch seed or deterministic flag, atomic gradient sums, and a silent fallback to a non-equivalent Python rasterizer.
9. **Tracks are not registered to one camera, and the rigs are not the same.** A half-pixel convention mismatch and `fy` being ignored in Blender separate Cycles from the Gaussian tracks, including the head-occlusion depth. The Gaussian tracks use a different three-light rig and composite in display-referred space. The Cycles "hair mask" is 4-spp visible-hair coverage that includes the root cap and excludes the beard. The three "identical rig" scripts differ in `key_dir`, skin overrides and depth filtering.
10. **Non-MIT and networked pieces in the wider pipeline.** GPL Blender and MPFB2 code at runtime, Marigold OpenRAIL weights with a Hugging Face fallback, Pixal3D's DINOv3 terms, the opt-in TRELLIS download, proprietary CUDA/MSVC toolchains, and hair fit targets generated by a cloud image-edit API.

**Key files (absolute)**
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\blender\render_studio_hair_cycles.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\blender\render_studio_bald.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\blender\render_studio_bare_cams.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\gaussian_hair.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\gaussian_hair_cuda.cu`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\hybrid_coupling.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\shade_micro_model.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\hair_engine_v3.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\hair\scalp_rectified_flow.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\eval\studio_bald.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src\moppet\core\blender_runner.py`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\LICENSES.md`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\pyproject.toml`
- `C:\Users\Public\Documents\Github\model-workflow\claude-moppet\docs\hair_4track_research_and_spec.md`
- `C:\Users\Public\Documents\Github\model-workflow\research_refs\SAFE-Hair\SAFE-Hair\safe_hair\models\conditioning.py`
- `C:\Users\Public\Documents\Github\model-workflow\research_refs\any-hair\addon\any_hair\core\ue_groom_export.py`
- `C:\Users\Public\Documents\Github\model-workflow\research_refs\GaussianHaircut\ext\diff_gaussian_rasterization_hair\cuda_rasterizer\forward.cu`
