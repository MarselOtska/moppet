# Photorealistic Bald-Head Character Process (`moppet` — Vela Marr Gold Standard)

This document records the **exact, verified end-to-end process** that produced the photorealistic bald Vela Marr head used in the GaussianHair experiment (`C:\Users\Public\Documents\Github\model-workflow\moppet\out\vela_marr_cc5port\03_skin\skin_baked.blend` → `04_hair_gaussian\bare_*.png`), **with all hair stages omitted**.

Use this playbook to reproduce the same visual standard on any new character reference pack (`Front`, `45°`, `Profile`, `Back`, plus optional `master` headshot and eye close-ups).

---

## 1. Toolchain & Paths

| Component | Exact Path / Setting |
|---|---|
| `moppet` repo | `C:\Users\Public\Documents\Github\model-workflow\moppet` |
| Python environment | `C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe` |
| Blender | `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` |
| Base seed `.blend` | `C:\Users\Public\Documents\Github\model-workflow\spikes\humanoid-a\body.blend` |
| Base adapter | `mpfb2_hd_v1` (`subdiv_level=1`, `53,514` verts, `67` morphs, 3D brows, 3D lashes, 4-layer refractive eyes) |

Run `doctor` first to verify Blender, CUDA/GPU, MediaPipe, and Rust core:

```powershell
C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe -m moppet.cli doctor
```

---

## 2. Pipeline Architecture (Bald Head Only — Stages 0 → 3 + Studio Cycles Pass)

The exact Vela Marr bald head came from **four core `moppet` stages (`ingest → base → fit_face → skin`)** followed by a **calibrated Blender 5.3 Cycles OptiX studio look-dev & 4-view parity render pass** (NO Stage 4 hair).

```text
Reference Pack (Front / 45° / Profile / Back / Eye close-ups / optional palette.json)
   │
   ▼  Stage 0: ingest (MediaPipe 478 + SAM2/ingest masks + GPU Marigold IID & normals)
00_ingest/
   │
   ▼  Stage 1: base (mpfb2_hd_v1 from body.blend, subdiv=1, 4-layer eyes, 3D lashes & brows)
01_base/base_hd.blend + landmark_map.json + stiffness/zone/cavity masks
   │
   ▼  Stage 2: fit_face (Multi-view PnP + NRICP + 140-step diff refine + 5-cycle V+H sculpt
   │                     + Deformation Transfer + auto-rerig + lid-contour eyelash refit)
02_face/face_fitted.blend + face_fitted.npz + cameras.json
   │
   ▼  Stage 3: skin (4K SkinGen ratio de-lighting + Z-buffer/front-lock projection +
   │                 temple hair-fringe chroma guard + RNM micro-pores + 10-zone roughness
   │                 + chromatic SSS + Oklab body harmonize + de-glared 2K iris)
03_skin/skin_baked.blend + skin_baked.glb + 4K PBR maps
   │
   ▼  Stage 3B: Calibrated Studio Cycles OptiX Bald Render + Back-Cam Alignment + 4-View QA Sheet
03_skin/studio_bald/bare_<view>.png + bare_depth_<view>.npy + bald_parity_sheet.png
```

---

## 3. Exact Schema-Verified Recipe (`recipe.json`)

> **Important:** `MoppetProject.init_recipe(...)` strictly validates every field name against `moppet.schema` (`BaseParams`, `FaceFitParams`, `SkinParams`). Only use the exact field names below.

### 3.1 `base` (`BaseParams`)

Adapt `phenotype`, `skin_tint_srgb`, and `skin_keep_chroma` to the new character's reference images/palette:

```json
{
  "adapter": "mpfb2_hd_v1",
  "source_blend_path": "C:\\Users\\Public\\Documents\\Github\\model-workflow\\spikes\\humanoid-a\\body.blend",
  "arm_deg": 20.0,
  "fore_deg": 14.0,
  "stance_m": 0.17,
  "arms_down": true,
  "subdiv_level": 1,
  "phenotype": {
    "gender": 0.0,
    "age": 0.45,
    "muscle": 0.45,
    "weight": 0.38,
    "proportions": 0.9,
    "height": 0.58,
    "cupsize": 0.55,
    "firmness": 0.65,
    "race": { "asian": 0.1, "caucasian": 0.8, "african": 0.1 }
  },
  "targets": {},
  "skin_tint_srgb": "#D4B5A0",
  "skin_keep_chroma": 0.35,
  "torso_side_depth_correction": 0.1,
  "include_3d_brows": true,
  "include_3d_lashes": true,
  "include_4layer_eyes": true
}
```

- **Phenotype notes:** `gender=0.0` is female, `1.0` is male; adjust `age`, `muscle`, `weight`, `height`, `cupsize`, `race` to match the new character.
- **Skin chroma notes:** For non-human/fantasy skin tones (like Vela Marr's `#7B82A3`), set `skin_keep_chroma: 0.85`. For natural human skin tones, use `0.25–0.45`.
- **Keep `include_3d_brows`, `include_3d_lashes`, and `include_4layer_eyes` all `true`** — refractive 4-layer eyes and lid-contoured 3D eyelashes are essential to photorealism.

### 3.2 `face` (`FaceFitParams`)

These exact optimization settings produced Vela Marr's geometry (`mean_vertex_move_mm = 1.98`, `max_vertex_move_mm = 6.93`, `loss_lm = 0.00383`, `loss_sym = 9.3e-7`):

```json
{
  "coarse_target_mesh": null,
  "enable_nricp": true,
  "nricp_iterations": 6,
  "enable_diff_refine": true,
  "refine_steps": 140,
  "learning_rate": 0.0004,
  "w_landmark": 2.5,
  "w_normal": 1.2,
  "w_silhouette": 1.5,
  "w_laplacian": 4.5,
  "w_edge": 1.0,
  "w_symmetry": 0.4,
  "w_anchor": 0.5,
  "use_deformation_transfer": true,
  "close_lip_seam": true,
  "enable_auto_rerig": true,
  "enable_sculpt_cycles": true,
  "cheekbone_prominence_mm": 0.0,
  "jaw_taper_mm": 0.0,
  "chin_projection_mm": 0.0,
  "submental_tighten_mm": 0.0,
  "almond_eye_tilt_mm": 0.0,
  "nose_bridge_height_mm": 0.0,
  "eyelid_hood_amount": 0.0,
  "upper_lip_volume_mm": 0.0,
  "lower_lip_volume_mm": 0.0
}
```

- **Start all semantic `*_mm` sculpt nudges at `0.0`** on pass 1 for a new character! (On Vela Marr, we later tuned `cheekbone_prominence_mm: 2.6`, `jaw_taper_mm: 4.2`, `chin_projection_mm: 1.0`, `submental_tighten_mm: 2.8`, `almond_eye_tilt_mm: 1.4`, `upper_lip_volume_mm: 0.5`, `lower_lip_volume_mm: 0.5` *after* inspecting her 50% overlays.)
- Do **not** skip `enable_sculpt_cycles: true` or `use_deformation_transfer: true`; both are baked into `refine_face.py` along with the submental chin-bump cleanup and lid-contour 3D eyelash refit (`apply_face_fit.py`).

### 3.3 `skin` (`SkinParams`)

Exact 4K SkinGen-style PBR bake parameters used on Vela Marr (`skin_baked.blend`):

```json
{
  "texture_size": 4096,
  "grazing_cutoff": 0.35,
  "visibility_eps_m": 0.0045,
  "delight_strength": 0.85,
  "delight_blur_sigma_px": 28.0,
  "specular_suppress": 0.5,
  "front_lock_boost": 12.0,
  "brow_skin_suppression": 0.75,
  "blink_lid_blend": 0.85,
  "pore_normal_strength": 0.45,
  "freckle_contrast": 1.0,
  "eyeshadow_strength": 1.0,
  "sss_strength": 0.4,
  "sss_tint_srgb": null,
  "lip_roughness": 0.46,
  "tzone_roughness": 0.44,
  "cheek_roughness": 0.58,
  "eyeshadow_roughness": 0.72,
  "inpaint_backend": "auto",
  "inpaint_detail_preserve": 0.35,
  "harmonize_body_oklab": true,
  "harmonize_strength": 0.92,
  "sss_falloff_rgb": null,
  "layers": [],
  "wrinkle_strength": 0.35
}
```

- Leave `sss_tint_srgb: null` and `sss_falloff_rgb: null` so `compute_chromatic_sss_falloff(...)` automatically adapts subsurface falloff to the character's skin tone.
- `bake_skin_pbr.py` includes **geometry-guided skin/hair mask refinement** (`refine_masks_with_geometry: true`), the **temple hair-fringe chroma guard**, **front-camera exclusivity** (`front_lock_boost: 12.0`), **C1-continuous bald-head albedo finish** (`enable_bald_finish: true`), and **C1 hairline roughness smoothing** (`smooth_roughness_hairline: true`) so both clean-shaven fantasy skin and bearded human portraits bake with zero hairline seams or roughness steps.
- `refine_face.py` automatically runs **silhouette-orbit + near-side landmark camera solving** (`solve_profile_camera: true`) on profile/near-profile views and **hair-safe 2D neck & shoulder silhouette ICP + bone retargeting** (`fit_neck_shoulders: true`) so a character built from a different-phenotype `source_blend_path` adapts its neck/shoulders while keeping the fitted head strictly frozen.

---

## 4. Running Stages 0 → 3 (Stop Before Hair)

Run cleanly via Python `MoppetProject` (no hair stage!):

```python
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Public\Documents\Github\model-workflow\moppet\src")
from moppet.pipeline import MoppetProject

proj = MoppetProject(r"C:\Users\Public\Documents\Github\model-workflow\moppet\out\<CHARACTER_NAME>_bald")
proj.init_recipe(
    r"<REFS_DIR>",
    name="<CHARACTER_NAME>_bald",
    base={...},   # from Section 3.1 (customized to character)
    face={...},   # from Section 3.2 (start nudges at 0.0)
    skin={...},   # from Section 3.3
)
# Stop at "skin" — strictly NO hair stage!
proj.build(from_stage="ingest", to_stage="skin", use_gpu_marigold=True, gpu_policy="fail_fast")
```

Outputs after this step:
- `02_face/face_fitted.blend`, `02_face/face_fitted.npz`, `02_face/cameras.json`
- `03_skin/skin_baked.blend`, `03_skin/skin_baked.glb`, `03_skin/skin_albedo.png`, `03_skin/skin_normal.png`, `03_skin/skin_roughness.png`, `03_skin/iris_albedo.png`

---

## 5. First-Class Studio Bald Pass (`moppet studio-bald`)

Stages 5–7 (fast OpenCV Back camera calibration, 3D collar-surface fit, Cycles OptiX bare-head render + exact 32-bit View-Z depth, optional render-only torso yaw scan, optional linear softbox/exposure solve via Blender's AgX LUT, 3-row PIL QA parity sheet, and unlit texture diagnostic) are built directly into the CLI:

```powershell
# Standard calibrated Cycles OptiX bare-head turnaround + QA sheet (fast < 3s back-cam calibration):
.venv\Scripts\python.exe -m moppet.cli studio-bald out\<CHARACTER_NAME>_bald

# For turntable reference packs (key stays camera-left across views, head turned on shoulders in profile):
.venv\Scripts\python.exe -m moppet.cli studio-bald out\<CHARACTER_NAME>_bald --rig-follow-camera --rig-mirror --torso-scan --solve-lights
```

Artifacts produced under `03_skin/`:
- `03_skin/back_cam_calibrated.json` — calibrated via fast OpenCV lower neck + shoulder silhouette (`y >= 64%`, `< 3 s`) at the Front camera's focal length.
- `03_skin/collar_measure.json` — robust Huber-fitted 3D collar surface `z = a + b*y + c*|x|` measured across Front, 45°, and Back.
- `03_skin/studio_bald/bare_<view>.png`, `bare_depth_<view>.npy` (32-bit float View-Z depth, `< 0.5 mm` verified against mesh), and `bare_objid_<view>.npy`.
- `03_skin/studio_bald/bald_parity_sheet.png`, `bald_parity_metrics.json`, `qa_zoom_<view>.png`, and `diag_unlit_views.png` (raw bake / finished albedo / roughness sampled unlit through solved cameras).

---

## 6. Calibrated Studio Cycles OptiX Bare-Head Render Reference Details

The dramatic jump in photorealism between EEVEE previews and the bald Vela Marr renders (`bare_03-01-front-head.png` etc.) comes from **rendering `03_skin/skin_baked.blend` directly in Blender 5.3 Cycles OptiX GPU with exact studio lighting, AgX color management, skin SSS/specular calibration, and the fitted charcoal crew-neck tee**:

1. **Hide/remove any hair objects** (`"hair" in obj.name.lower()` or `obj.type == "CURVES"`), and remove default lights/cameras. Keep **body mesh, 4-layer eyes, 3D eyelashes, and 3D eyebrows**.
2. **Enable Cycles GPU (OptiX → CUDA fallback):**
   - `samples = 64` (48 for fast iteration), `use_denoising = True`
   - `max_bounces = 6`, `diffuse_bounces = 2`, `glossy_bounces = 3`, `transmission_bounces = 4`
   - `view_transform = "AgX"`, `exposure = 0.0`, `film_transparent = False`
3. **Dual Light-Path Studio World (Exact Studio Mid-Grey Backdrop + Soft Sculpted Ambient):**
   - `ShaderNodeLightPath("Is Camera Ray")` mixes:
     - Environment rays (`Fac=0`): `Color = (0.28, 0.28, 0.30, 1.0)`, `Strength = 0.38`
     - Camera rays (`Fac=1`): `Color = (0.145, 0.139, 0.145, 1.0)`, `Strength = 1.0` (matches reference studio grey ~`#696769`; adjust to reference corner median if the new character uses a different studio backdrop!)
4. **7-Light 360° Balanced Studio Softbox Rig** (all `AREA` lights tracking `head_center = hc`):
   | Light | Offset from `hc` (m) | Energy (W) | Size (m) | Linear RGB Color |
   |---|---:|---:|---:|---|
   | `Key` | `(+0.60, -0.95, +0.42)` | `14.8` | `0.95` | `(1.00, 0.96, 0.97)` |
   | `Fill` | `(-0.75, -0.80, +0.15)` | `9.8` | `1.25` | `(0.98, 0.97, 1.00)` |
   | `SideKeyR` | `(-0.95, +0.05, +0.35)` | `9.2` | `1.05` | `(1.00, 0.96, 0.97)` |
   | `Clamshell` | `(-0.10, -1.10, -0.20)` | `2.0` | `1.30` | `(1.00, 0.96, 0.98)` |
   | `Top` | `( 0.00, -0.05, +0.92)` | `16.8` | `1.05` | `(1.00, 0.96, 0.97)` |
   | `BackKeyL` | `(+0.65, +0.95, +0.42)` | `39.0` | `1.05` | `(1.00, 0.95, 0.95)` |
   | `BackKeyR` | `(-0.65, +0.95, +0.38)` | `37.0` | `1.10` | `(1.00, 0.95, 0.95)` |
5. **Cycles AgX Skin & Brow Shader Polish:**
   - On skin/body Principled BSDF:
     - `Subsurface Weight = 0.20`
     - `Specular IOR Level = 0.32`
     - If `Skin ΔE > 3.5` against the reference photos under AgX, insert a `ShaderNodeHueSaturation` on `Base Color` and calibrate `Saturation` / `Value` (for Vela Marr: `Sat = 1.12`, `Val = 0.90`).
   - On 3D eyebrow material (if unlinked): set `Base Color` to match the character's measured brow color under AgX.
6. **Optional Studio Crew-Neck Tee** (matches studio turnaround shirts cleanly):
   - Extract body faces below `z_collar_front = z_chin - 0.100` (interpolating up to `z_collar_back = z_chin - 0.055`), offset `+2.2 mm` along vertex normals, run 18 bmesh Laplacian smoothing passes on the open collar boundary loop, add `SUBSURF (render_levels=2)` + `SOLIDIFY (1.8 mm)`, and assign matte cotton (`Roughness = 0.92`, `Specular IOR Level = 0.08`, `Sheen Weight = 0.35`, Base Color matched to reference shirt).
7. **Exact OpenCV Camera Application** (`K, R_w2c, t_w2c` → Blender `matrix_world` via `R_bl_c2w = R_w2c.T @ diag([1, -1, -1])`, `t_c2w = -R_w2c.T @ t_w2c`, `sensor_fit="HORIZONTAL"`, `sensor_width=36.0`, `lens = K[0,0]*36/iw`, `shift_x = (iw*0.5 - K[0,2])/iw`, `shift_y = (K[1,2] - ih*0.5)/iw`).
8. **Optional Exact Cycles 32-Bit View-Z Depth Pass** (if the bald head will later be fed into GaussianHair):
   - Override `view_layer.material_override` with `ShaderNodeCameraData("View Z Depth") -> ShaderNodeEmission`, world `(1e6, 1e6, 1e6)`, `samples=1`, `use_denoising=False`, `view_transform="Raw"`, `OPEN_EXR` 32-bit, reload in Blender via `bpy.data.images.load(...)`, flip Y (`[::-1]`), and save `bare_depth_<view>.npy` (verified `< 0.5 mm` agreement with OpenCV `p_cam[:, 2]`).

---

## 7. Visual-Loop Iteration Protocol (Bald-Head 1:1 Parity)

After Pass 1 renders all calibrated turnaround views (`768×768`), inspect BOTH `bald_parity_sheet.png` AND `diag_unlit_views.png` (unlit camera-space raw bake / finished albedo / roughness strip — immediately separates texture/seam/roughness-step bugs from Cycles lighting bugs!):

1. **Skin Lab ΔE (report all three in `bald_parity_metrics.json`):**
   - `skin_dE_medians` (CIE76 Lab distance between median reference and render skin colors — tone parity): target **`< 3.5`** across Front, 45°, and Profile (ideal **`< 2.0`**).
   - `skin_med_dE_lowpass` (σ=4 px low-pass per-pixel Lab ΔE — shading/tone distribution without pore/stubble phase noise).
   - `skin_med_dE` (strict per-pixel Lab ΔE — note bearded separate-shot references carry an irreducible ~8–11 per-pixel whisker/shadow phase floor even when tone parity is `< 1.0`).
   - Also check `depth_p50_err_mm < 0.5 mm` and `fg_iou_hairfree_rows >= 0.95`.
2. **Facial Feature Alignment (50% Overlay Visual Check — NEVER trust scalar metrics alone!):**
   - Eyes: socket shape, canthal tilt, iris color/size, upper-lid eyelash hug (zero floating lashes!).
   - Nose: bridge height, tip projection, alar width (Front + Profile).
   - Lips: cupid's bow, upper/lower fullness, closed lip seam (zero dark mouth slit or ghosted double lip!).
   - Lower face: jawline taper, chin projection, **smooth submental underside (zero chin bump!)**.
   - Ears: cartilage shape, placement, and clean skin UV (zero hair-color bleed or pale tragus specular smear!).
   - Forehead/scalp & neck: verify zero hairline band, zero roughness sheen step across the hairline, and zero throat-rim speckles (note the skin mask excludes the scalp, so only visual inspection catches scalp seams).
3. **Iterate cleanly with `proj.patch_recipe(...)` and isolated project directories / `--tag` snapshots:**
   - Never share a single `out/<name>` directory between concurrent sessions or overwrite QA passes without `--tag`.
   - Geometry issues → patch `face` semantic nudges (`cheekbone_prominence_mm`, `jaw_taper_mm`, `chin_projection_mm`, `submental_tighten_mm`, `almond_eye_tilt_mm`, `nose_bridge_height_mm`, `eyelid_hood_amount`, `upper_lip_volume_mm`, `lower_lip_volume_mm`) → re-run `proj.build(from_stage="fit_face", to_stage="skin", ...)`.
   - Skin tone/specularity/roughness issues → patch `skin` (`delight_strength`, `sss_strength`, `cheek_roughness`, `tzone_roughness`, `lip_roughness`, `symmetry_deshadow_strength`, `scalp_mottle_strength`, `detail_band_gains`) or re-run `moppet studio-bald --solve-lights` → re-inspect!
   - Repeat (typically 2–4 fast cycles) until the 50% overlays lock onto the reference face across Front, 45°, Profile, and Back!
