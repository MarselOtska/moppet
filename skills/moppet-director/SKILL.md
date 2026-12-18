---
name: moppet-director
description: Agentic playbook for building and visually refining CC5/iClone-quality realistic 3D characters from multi-view reference images using the moppet MCP server and Workbench viewer.
---

# moppet Director Playbook

Follow this structured 3-checkpoint workflow whenever building a realistic character with `moppet-mcp`:

## Stage 0 — Ingest & Audit
1. Call `moppet_doctor()` to verify Blender, GPU VRAM, and that the user's ComfyUI queue is idle before starting heavy GPU work.
2. Call `moppet_ingest(project_dir, refs_dir, name, ...)` and review the returned audit:
   - Check `missing_recommended_views` (`front`, `three_quarter`, `profile`, `back`).
   - Note any warnings or contradictory reference angles before building.

## Checkpoint 1 — HD Base & Direct Multi-View Face Sculpt
1. Call `moppet_build(project_dir, from_stage="base", to_stage="fit_face")` then `moppet_score(project_dir)`.
2. Inspect `05_eval/compare_sheet.png` visually across **front**, **three-quarter**, and **profile**:
   - Check front cheekbone width, jawline taper, chin projection, nose bridge, eyelid hood, and lip volume.
   - If front likeness needs polish, call `moppet_refine(project_dir, "face", {...}, rebuild_to="eval")` with bounded semantic nudges (`jaw_taper_mm`, `cheekbone_prominence_mm`, `eyelid_hood_amount`, `upper_lip_volume_mm`, `lower_lip_volume_mm`).
3. Present the face sculpt comparison sheet to the user for Checkpoint 1 approval before investing time in skin/hair polish.

## Checkpoint 2 — SkinGen 4K PBR Skin & 4-Layer Eyes
1. Call `moppet_build(project_dir, from_stage="skin", to_stage="eval")`.
2. Inspect `05_eval/compare_sheet.png` and close-up crops:
   - Confirm zero dark nostril rims, zero doubled brows, clean closed-blink lids, vivid freckles/makeup without baked studio shadows, and crisp cornea catchlights in Workbench **Portrait studio** lighting.
   - Tune via `moppet_refine(project_dir, "skin", {...})` (`delight_strength`, `pore_normal_strength`, `lip_roughness`, `brow_skin_suppression`, `sss_strength`).
3. Present Skin & Eyes to the user for Checkpoint 2 approval.

## Checkpoint 3 — Two-Track Hair & Final Polish
1. Call `moppet_build(project_dir, from_stage="hair", to_stage="eval")`.
2. Inspect all turnaround views plus the **eyes & parting close-up** in the Workbench Three.js viewer (`Portrait studio` lighting):
   - Verify silhouette match, smooth root-lifted part with zero scalp cap poke-through, soft hairline, ear tuck, and warm luminous anisotropic sheen (never muddy grey).
   - Refine via `moppet_refine(project_dir, "hair", {...})` (`archetype`, `part_offset_x_mm`, `root_lift_mm`, `volume_scale`, `length_scale`, `ear_tuck_strength`, `end_turn_under`, `warmth_shift`, `root_darkness`).
3. Confirm `metrics.json` passes all structural guardrails (`bone_count >= 20`, `morph_count >= 50`, `hair_triangles <= 35000`, `passed_gates == true`) and present the final `.glb` to the user.
