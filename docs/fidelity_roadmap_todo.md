# Character Fidelity Roadmap & TODOs

Actionable architectural upgrades and workstreams identified during bald-head & hair parity qualification on **Rex Thorbo** and **Vela Marr**.

---

## 0. Pluggable Model Selection (CLI + Workbench UI)

- **Hard licensing & model policy (Owner Ruling 2026-12-10):**
  - **Qwen-Image 2.1 Edit:** **DO NOT USE** (non-commercial as-is; not needed).
  - **Pixal3D:** **MIT — APPROVED** (recorded in `LICENSES.md`).
  - **Approved / Preferred Reference-Edit & Diffusion Backends:** **MOSS** (local ComfyUI `moss_image_sft` / edit), **GPT-Image 2.6** (API / Codex), and **Nano Banana** (internal `image-generator` / Gemini image edit).
  - **360° Proportion / Orbital Prior:** **MiniMax H3** (local orbital proportion check / 3-ring fill) alongside `Pixal3D`.
- **Architecture requirement:**
  - Expose every generative/prior backend behind a clean pluggable provider registry (`moppet.priors.registry` / recipe config) selectable via:
    1. **CLI flags & `recipe.json`** (e.g. `--ref-edit-model moss|gpt-image-2.6|nano-banana`, `--hair-shell-model pixal3d|visual-hull`, `--orbit-model h3|none`), and
    2. **Workbench UI** model picker dropdowns so users can choose the exact models they want to run per character/stage.

---

## 1. Bald-Head Fidelity Remaining Gaps (Before Hair Pass)

1. **Rex Thorbo — Clean-Shaven + Bald Reference Regeneration:**
   - Beard hair covers Rex's chin, jaw, cheeks, and upper neck; regenerate hair-free **and completely clean-shaven (including neck beard)** turnaround views via Nano Banana / MOSS / GPT-Image 2.6 so geometry and bare skin fit 1:1 without painted beard texture obscuring the jawline/neck.
2. **Rex Thorbo — Forehead Brow-Shelf Bump (`z = 1.645`):**
   - Root cause diagnosed: a `7.8 mm` cliff (`dy = -6.6 mm` at `z = 1.64` → `+1.2 mm` at `z = 1.66`) right where `build_base_hd.py`'s binary `scalp` stiffness wall (`co[:, 2] > eye_mid[2] + 0.62 * ipd`) collides with forward-pulled brow/glabella vertices.
   - Fix: smoothly ramp `scalp` stiffness across a wide 45 mm vertical forehead-to-crown band (`0.15 → 0.55`) and damp profile forehead contour/normal pulls above nasion unless bare-skull silhouettes are provided.
3. **Rex Thorbo — Shoulder-to-Neck Connection Proportions:**
   - Neck-to-shoulder volume is still slightly undersized vs reference; validate/fit full 3D upper-torso & neck-to-shoulder proportions using a **360° orbital (`MiniMax H3`)** / multi-view proportion pass before locking the bare head+shoulders base.
4. **Vela Marr — Minor Ear Delta:**
   - Small remaining ear position/size delta vs original reference (low priority; largely absorbed by aligned bare-head hair transfer, optionally tightened with bare-ear pin fit).

---

## 2. Skin Layering, Sampled Color Rules & Face Texture Array (UDIM)

- **Sampled, Palette-Invariant Segmentation (Zero Hardcoded RGB Rules):**
  - Never hardcode character-specific color rules (e.g. lavender `b - r > 14` or blonde `r > b + 8`).
  - Automatically sample each character's skin/hair CIE Lab statistics, and for aligned-vs-bare hair transfers compute **`ΔLab(aligned, bare)` + `bare_depth`** so raw hair/skin masks work identically on every human and fantasy palette.
- **Clean Base Skin Layer + Pattern Texture Layers:**
  - Bake a **pure, uniform bare-skin base layer** (clean-shaven, hair-free, micro-pore normal + anatomical SSS).
  - Let **separate texture / SkinGen layers** handle all surface patterns (freckles, makeup, blush, scars, tattoos, skin mottling), while **3D grooms** handle scalp hair, eyebrows, and beard.
- **Face Texture Array / Multi-Tile UDIM Face Atlas:**
  - Upgrade from the single shared `4K` body+face UV atlas (~14% face texel area) to a multi-tile UDIM / texture-array layout:
    - **Tile 1001 (`4K`):** Dedicated Face & Front Neck (~6× higher facial texel density).
    - **Tile 1002 (`2K–4K`):** Cranium, Scalp, Back of Neck & Rear Ears.
    - **Tile 1003 (`4K`):** Torso, Arms, Hands, Legs (OKLab-harmonized to Tile 1001).
    - Optional per-zone micro-detail array (pore/wrinkle/roughness) indexed by `skin_zone_mask`, with automatic single-atlas packer for lightweight glTF web export.

---

## 3. Dedicated 3D Beard & 3D Eyebrow Hair Pass

- **Stage 0 Beard Detection (Shipped):** `IngestAudit` computes `has_beard`, `beard_score`, and `facial_hair_regions` (`chin`, `jaw`, `mustache`) and emits an audit warning.
- **Future Hair Pass Session:**
  - Pair the clean-shaven bare-skin jaw/chin/neck base with dedicated 3D beard, mustache, sideburn, and eyebrow strand/card grooms bound to the fitted face mesh & facial morphs.

---

## 4. Aligned Diffusion Hair Transfer + Length-Matrix Combed 100K Strand Styling (Core Hair Architecture)

### 4.1 Drift-Free Aligned Hair Reference Transfer
- Lock the bare 3D head first (`bare_<view>.png` + 32-bit `bare_depth_<view>.npy` + `EarPinna_Exclude`).
- Transfer the reference hairstyle onto our bare renders using a **pluggable backend (`MOSS` / `GPT-Image 2.6` / `Nano Banana` — NO Qwen 2.1)** using a **joint multi-view grid** (or cross-view conditioned sequence) scored against the full **3D-projected `(width, crown_top, hem_bottom)`** envelope so Back hair matches Front/Profile scale (`0%` shrinkage).
- Extract raw hair masks via palette-invariant **`ΔLab(aligned, bare)` + `bare_depth`** (never hardcoded lavender/blonde thresholds). Keep aligned renders strictly for hair/grooming; keep original high-res references for Stage 3 face albedo.

### 4.2 Re-Testing AnyHair + Pixal3D (MIT Approved)
- Re-enable **AnyHair** in testing alongside Tracks 1–3 using MIT-approved **Pixal3D** hair shells built from the aligned references.
- **No destructive forehead face-cut:** Instead of deleting triangles intersecting the skull (which shaved a bare band across the forehead/temples and capped IoU at `0.72`), push skull-intersecting hairline shell vertices outward to **`scalp + 1.5 mm`** and cut only the anterior face aperture strictly below the canonical hairline.

### 4.3 Creative 4-Stage Solution for Combed Long Hair ("100K Long Strands Combed Into Style")
*Core insight: Vela's front hair is NOT short bangs — it is full-length (`24–30 cm`) hair rooted along a left side-part, combed laterally across the forehead/temples, tucked behind both ears, and terminating at the chin-length bob hem.*

1. **Stage A — Canonical Scalp Banding:**
   - Partition `CanonicalScalpMap` `[0, 1]^2` into concentric anatomical bands × azimuthal sectors (`part line / crown → frontal arch → fronto-temporal → parietal → retro-auricular → occiput → nape`), split cleanly across the detected part line (`side ∈ {-1, +1}`).
2. **Stage B — Estimate Scalp-Band → Hair-Length Matrix `L(band, sector)` *Before* Strand Generation:**
   - Extract the 360° 3D lower hem contour `z_hem(θ)` from aligned multi-view hair masks.
   - Trace surface-hugging **combed geodesic paths** from each scalp band along the multi-view Gabor orientation field lifted onto the outer hair shell (`Pixal3D` / `Omega_hair`), routing **around `EarPinna_Exclude`** down to `z_hem(θ)`.
   - Measure arc length along each combed path → populate the scalp **Hair-Length Matrix `L(u, v)`** (naturally yielding longest `26–30 cm` strands at the crown/front hairline and shortest `8–12 cm` strands at the lower nape for a uniform chin-length bob).
3. **Stage C — Spawn Constant-Length 100K Unstyled Strands:**
   - Generate `100K` strands (or `1K` master guides + hierarchical children) rooted on `CanonicalScalpMap` with **inextensible segment lengths locked to `L(root_uv)`** — preventing the optimizer from ever cheating by shrinking front hair into short bangs.
4. **Stage D — Two-Pass Combing & Styling Solver:**
   - **Pass 1 (Layered Geodesic "Wet-Comb"):** Route guides in head-shell geodesic coordinates `(s_surface, h_loft)` driven by part-line repulsion, multi-view Gabor flow, and topological ear-tuck deflection around `EarPinna_Exclude`, stacking loft heights cleanly from nape → temple → crown (shingle layering = zero tangle / zero interpenetration).
   - **Pass 2 (Inextensible ADMM Cosserat "Dry-Volume" + Hierarchical Clumping):** Relax inextensible rods (`admm_cosserat_rod.py`) against skull/ear/shoulder colliders + outer `Pixal3D` silhouette, apply 3-level clumping (`80 macro locks → 400 meso clumps → 100K strands` + `6%` flyaways + hairline baby-hair density taper), and gate on Cycles + held-out `3/4 Back` view.
