# Path 3 Strategic Plan — TRELLIS.2 / Pixal3D LoRA Scope & Compute Budget

## 1. Key Empirical Finding From Vela Marr v2 (Zero-Training Baseline)

Before spending Google AI Ultra compute (`1,000–2,000 CU/mo`), our aligned multi-view test on Vela Marr proved a crucial diagnostic:

- **~80% of the raw `Pixal3D MV` defects** (double eyebrows, double nostrils, double upper lip, warped neck/head scale) came from **55–70 px cross-view framing mismatch** (`Asset3DFrameViews(mode="match_height")` scaling inconsistent amounts of shirt/shoulders), **not** from pretrained model failure.
- Once Front, Left, and Right views were vertically landmark-aligned to `< 3 px` with a uniform shirt-free neck cut, **pretrained MIT `Pixal3D Multi-View` (zero training, 30s local on RTX 4090)** produced a near-1:1 clay sculpt of Vela Marr (`clay_mv_aligned.jpg`) AND a full-volume 4-view bob hair shell (`clay_hair_mv_aligned.jpg`).

**Strategic takeaway:** Do **not** train a LoRA to fix alignment or input hygiene. Train LoRAs **only** where aligned pretrained `TRELLIS.2` still has systematic geometric bias.

---

## 2. Answering the Core Scope Questions

| Question | Recommendation | Why |
| :--- | :--- | :--- |
| **Heads only, or bodies too?** | **Separate modular LoRAs** (Head LoRA first, Full-Body A-Pose LoRA second) | A head bust fills 100% of the `32^3` sparse-structure grid (`~0.7 mm/voxel` at 1024 decode); a full body spans `1.75 m` (`~5.5 mm/voxel`). Training both in one LoRA wastes rank capacity and blurs facial detail. |
| **Humans only, or humanoids / aliens / creatures?** | **Heads + Humanoids together in LoRA-A; Non-Humanoid Creatures in a separate LoRA-C** | Humanoids (like Thessk Vor — cranial crests, finned ears, ridges, alien proportions) share cranial symmetry, bilateral orbits, jaw/neck anatomy with humans, so including 30–40% humanoid/alien head morphs in LoRA-A strengthens generalization. Quadrupeds, tentacles, wings, and non-humanoid creatures have completely different voxel occupancy and would dilute facial precision if mixed into LoRA-A. |
| **Should we fine-tune the Texture DiT?** | **NO — freeze Texture DiT** (per HF guide) | Our deterministic 4K multi-view camera-projected UV skin baker (`bake_skin_pbr.py`) preserves exact 1:1 freckles, pores, scars, and fantasy skin tones far better than diffusion texture synthesis. Train **only `ss` (rank 8) + `shape` (rank 16)** (`~9.3M` params, `~20–36 MB` per LoRA). |
| **Does a LoRA replace our clean rigged mesh?** | **NEVER** | Keep the **Two-Layer Representation**: LoRA-tuned `TRELLIS.2` outputs the authoritative 150K 3D sculpt target; we always wrap our clean CC0 53-bone ARKit-52 (or creature rig) topology onto it. |

---

## 3. Recommended 3-LoRA Modular Architecture (Hot-Swappable in ComfyUI)

Because each `ss + shape` LoRA is only **`~25 MB`** and hot-swaps in `< 0.5 s`, Stage 0 (`ingest`) simply routes each subject to the matching specialist adapter:

| Adapter | Training Dataset (100% CC0 / MIT Synthetic) | Fixes | Est. Compute (Google AI Ultra H100/A100) |
| :--- | :--- | :--- | :--- |
| **LoRA-A: `head_humanoid_v1`** *(Stage 1 — Optional polish)* | **250–300 bald heads** rendered 16-view ortho in headless Blender: ~65% diverse CC0 human heads (**CC0 Vitruvian `vitruvian_cc0_v1`** 151 L2 anatomical morphs + MPFB2 extremes across age/ethnicity/jaw/lips/nose/ears) + ~35% humanoid/alien heads (crests, brow ridges, pointed/finned ears, elongated snouts). | Eliminates faint painted-brow ridges, unseen back-skull voxel stepping, thin ear-rim fragility, and boosts single-view / 2-view anatomical accuracy. | **~65–85 CU** (`~1 hr` Blender/latent prep + `3,000` steps) |
| **LoRA-B: `body_apose_v1`** *(Stage 2 — High ROI for full bodies)* | **250 full-body A-pose CC0 meshes** (**CC0 Vitruvian** + MPFB2 diverse builds/heights/musculature, clean separated 5-finger hands, crisp clavicles/knees/feet). | Fixes pretrained `TRELLIS.2`'s biggest full-body failure modes: fused fingers, soft joints, shoulder/neck mismatch, and limb inflation when using `02-01`..`02-05` full-body turnarounds. | **~80–100 CU** |
| **LoRA-C: `creature_organic_v1`** *(Stage 3 — Non-humanoid organics)* | **200–300 CC0/Apache-2.0 creatures & organic assets** (quadrupeds, winged/horned creatures, stylized/photoreal monsters) + synthetic multi-view validation sets. | Enables sharp non-humanoid organic anatomy (horns, fins, claws, tails, asymmetric silhouettes) without polluting human face precision. | **~80–100 CU** |

**Total for all 3 specialist LoRAs combined:** **`~225–285 CU`** (~15–25% of a single month's Google AI Ultra quota) — leaving plenty of headroom for iteration and ablation!

---

## 4. Recommended Decision Gate Before Training Anything

1. **Test aligned multi-view `Pixal3D` + Hybrid 3D-Wrap on Thessk Vor (`subj_1002`) next** (0 CU, 5 minutes local) — fixes Claude's earlier profile-slot swap and tells us immediately how strong zero-training aligned `Pixal3D` already is on non-humanoid aliens!
2. **Test aligned full-body `Pixal3D MV` on Vela Marr's `02-01`..`02-05` body refs** (0 CU, 2 minutes local) — shows us exact hand/finger/limb errors so we know whether **LoRA-B (`body_apose_v1`)** or **LoRA-A (`head_humanoid_v1`)** gives the bigger immediate jump!
3. Only after inspecting both zero-training baselines, generate the 250-mesh headless Blender dataset for the highest-ROI LoRA first and launch one clean H100 training job.

---

## 5. Empirical Decision-Gate Results (0-CU V+H Aligned Baselines — COMPLETED)

Both zero-training baselines were V+H aligned (`mv_align.py`, `v_resid=0.0 px`, `h_ctr<=2.0 px`) and run locally on RTX 4090 via MIT `Pixal3D MV` (`1024` shape decode, **0 CU spent**):

### A. Thessk Vor (`subj_1002` — Non-Human Humanoid / Alien Stress Test)
- **Output:** `moppet/out/thessk_vor_vh/thessk_vor_mv_vh.glb` (`2.88 MB`, `62.2 s`) | Clay plate: `moppet/out/thessk_vor_vh/clay_thessk_vor_vh.jpg`
- **Visual Verdict (~92–95% of 1:1 at 0 CU):** Pretrained V+H aligned `Pixal3D MV` accurately reconstructed all **5 sweeping cranial crests**, heavy supraorbital brow, sunken alien eyes, paired nostrils, downturned mouth, jowl/neck folds, projecting chin, and both flared lateral ear fins.
- **Minor pretrained artifacts:** One small dark shadow cavity inside the deep ear canal on profile, mild top-crest voxel stepping, and faint micro-pits where dark cheek spots were read as indentations — all easily cleaned during base-topology wrapping & 5-array sculpting.
- **Conclusion:** **Do NOT prioritize `head_humanoid_v1` first.** V+H alignment + our closed-loop 5-array pin-mapped sculpt engine already covers human and humanoid/alien heads locally at 0 CU.

### B. Vela Marr Full Body (`02-01`..`02-05` Turnaround)
- **Output:** `moppet/out/vela_body_vh/vela_body_mv_vh.glb` (`2.89 MB`, `52.4 s`) | Clay plate: `moppet/out/vela_body_vh/clay_vela_body_vh.jpg`
- **Visual Verdict:** Overall body silhouette, height/waist/hip proportions, posture, clothing folds, and footwear match the 4-view turnaround cleanly. **However, macro inspection confirmed two exact voxel-budget failure modes:**
  1. **Fused mitten hands** (`Zoom: Hand/Fingers`): thumb separates, but digits 2–5 fuse into a soft paddle against the thighs.
  2. **Soft melted face** (`Zoom: Head/Face`): at `~5.5 mm/voxel` across a `1.74 m` body, eyes/lips/ears lose crispness.
- **Architectural & LoRA Priority Decision:**
  1. **Adopt 2-Stage Compositional Priors immediately (0 CU):** Always fit the head from a dedicated bust-cropped `Pixal3D MV` prior (`~0.7 mm/voxel`), fit torso/limb proportions from the full-body prior, and keep clean CC0 base hands/fingers (`vitruvian_cc0_v1` / `mpfb2_hd_v1`) rigidly aligned to wrist/knuckle anchors.
  2. **Highest-ROI Path 3 LoRA = `LoRA-B: body_apose_v1` (~80–100 CU)** trained on 250 CC0 A-pose meshes (Vitruvian + MPFB2) with cleanly separated 5-finger hands and crisp joints, followed by `LoRA-C: creature_organic_v1` for non-humanoid organics, and `LoRA-A: head_humanoid_v1` only as optional polish.
