# Findings: CONV

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `CONV` area of the moppet code review. No validator checked this area; the review checked these findings directly, and work item W-432 of the main report holds the result. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Applicable rules
- "Every model: Z up, metres, front -Y, left +X, standing on z = 0": applies. moppet ships a character GLB, FBX and USD that the Workbench viewer loads.
- "one part per moving thing (`COMPONENT__MATERIAL` names)": applies. It covers the exported object and mesh names, and the materials on each moving part.
- "rest pose = reference pose = bind pose": applies. moppet bakes an arms-down pose into the rig.
- "Before reporting a model or an animation as done, look at it close up in the Workbench viewer (it plays clips) and with `forma-directed/workflow/lit_review.py`.": applies. The Workbench part is in `SKILL.md`. `lit_review.py` is not.
- "BoneDry's walk, run and gait generators assume the subject faces +X: turn the asset with `glb_yaw.py`": does not apply. moppet does not call BoneDry.
- "After changing the workflow tools, run `run_examples.py`": does not apply. moppet is not a workflow tool.
- "Build in Forma: start the Workbench with ...": does not apply. moppet does not use the Forma build cycle.
- "Do not change the other engines ... `model-workflow-fixes` branch": does not apply. It concerns engine repos.
- "Built binaries: `<repo>/target/release/`": does not apply. It concerns engine repos.

## Findings

### CONV-1. Nothing checks or enforces z = 0 for the shipped asset in the common case
- rule: "standing on z = 0" (`C:\Users\Public\Documents\Github\model-workflow\CLAUDE.md`). `forma-directed\workflow\README.md` says "it stands on z = 0".
- severity: P2
- confidence: medium. I did not trace the whole pipeline order. I did not check whether `mesh_hygiene.py` or the hair and wardrobe stages move the body afterwards.
- location: `blender/pose_arms.py:63-82` and `blender/pose_arms.py:116`; `eval/export_checks.py:970-971`
- anchor: `if STANCE: pose_legs(arm_obj, float(STANCE))` and `"bbox_min": [round(float(x), 4) for x in mins] if verts else None,`
- problem: The only code that puts the soles on z = 0 is `pose_legs`. It runs only when `stance_m` is set. The schema allows `None` ("None keeps the template's A-pose legs", `src/moppet/schema.py:137`). With `None`, or with `arms_down` only, nothing lifts or drops the body. `export_checks.py` records `bbox_min` but never asserts that min z is about 0. `make_deliverables.py` and `run_hygiene.py` do not check it either. If the pipeline fits or re-poses the mesh after the lift, nothing catches a drift.
- fix: After the last pose or fit step, and before every GLB, FBX and USD export, translate the armature and meshes so min z over the skinned vertices is 0. Add an assertion `abs(bbox_min[2]) < 1e-3` to `eval/export_checks.py`. Do the same in `eval/make_deliverables.py`.
- verify: Run `moppet deliver` with `stance_m: None`. Check that `bbox_min[2]` in the export check JSON is within 1 mm of 0. Confirm the check fails when the body is offset by 5 cm.

### CONV-2. Exported object, mesh and material names do not follow `COMPONENT__MATERIAL`
- rule: "one part per moving thing (`COMPONENT__MATERIAL` names)" (`CLAUDE.md`). `forma-directed\workflow\README.md` says "Several materials on one moving thing: name them `COMPONENT__MATERIAL`" and "Identifiers only ..., unique across the file".
- severity: P2
- confidence: medium. I did not open every exported scene. I did not confirm whether the Workbench or `glb_components.py` needs the double underscore for moppet's skinned body. The body is one skinned mesh with 67 morphs, so merging by moving component may not apply to it.
- location: `blender/build_base_hd.py:577`, `blender/build_base_hd.py:614`, `blender/build_lashes_brows.py:305`, `blender/build_lashes_brows.py:341`, `blender/apply_hair.py:91`, `blender/apply_hair.py:142`
- anchor: `basemesh.name = f"{name}_body"` / `mat.name = f"{name}_skin"` / `bpy.data.materials.new(name="moppet_hair_cards")` / `bpy.data.meshes.new(f"{prefix}_eyelashes")`
- problem: Parts use single-underscore names such as `<name>_body`, `<prefix>_eyelashes` and `<prefix>_eyebrows`. Materials are named `moppet_hair_cards` and `moppet_hair_cap`. No export step renames them to `COMPONENT__MATERIAL`. A sibling tool that splits names on `__` (`glb_components.py`, the Workbench part lists) cannot recover component and material. Unique names across the file are also not enforced. `mesh_hygiene.py` and the `apply_*` scripts export every mesh object as-is.
- fix: Add one naming pass before `export_scene.gltf` in `mesh_hygiene.py`, `apply_face_fit.py`, `apply_hair.py`, `apply_skin_pbr.py`, `build_base_hd.py` and `build_vitruvian_cc0.py`. Rename objects and meshes to `body__skin`, `eye_L__iris`, `hair__cards` and so on. Assert that names are unique identifiers. Or state in the moppet README that skinned characters are exempt.
- verify: Load the GLB with trimesh or pygltflib. Check that every mesh node name matches `^[A-Za-z0-9]+(_[A-Za-z0-9]+)*__[A-Za-z0-9_]+$` or is a documented exception, and that all names are unique.

### CONV-3. FBX and USD are exported with Blender default axis and scale options, with no explicit convention
- rule: "Z up, metres, front -Y, left +X" (`CLAUDE.md`)
- severity: P2
- confidence: low. I did not find the actual deliverable FBX and USD writer. The only calls I found are in `export_checks.py`, which is a load check, so this may only be a test path. I did not verify Blender 5.3 defaults for USD orientation and units.
- location: `eval/export_checks.py:994-999`; `src/moppet/export/lod_baker.py:509`; `blender/export_groom_abc.py:30`
- anchor: `r = bpy.ops.export_scene.fbx(filepath=path, use_selection=False, add_leaf_bones=False,` / `global_scale: float = 100.0,`
- problem: The FBX and USD calls pass no `axis_forward`, `axis_up`, `global_scale` or `apply_unit_scale`, and no USD orientation or units options. The resulting up axis, front axis and unit of the shipped FBX and USD therefore depend on Blender defaults. The Alembic groom export deliberately scales by 100 ("meters -> Unreal centimeters"). This is outside the stated metres rule. Nothing checks it against the rule, and nothing documents it.
- fix: Pass explicit axis and scale arguments in the FBX and USD exports, matching the convention you choose. After export, assert on the written file that the bounding-box height is about 1.5 to 2 m and the nose points to -Y or the intended forward. Document the Alembic cm exception in `README.md`.
- verify: Re-import the FBX and USD in Blender. Check `dimensions.z` is in metres, and that the face normal and eye direction point along -Y (Z-up).

### CONV-4. Required pre-"done" review step with `lit_review.py` is absent from moppet's own workflow documents
- rule: "Before reporting a model or an animation as done, look at it close up in the Workbench viewer (it plays clips) and with `forma-directed/workflow/lit_review.py`." (`CLAUDE.md`)
- severity: P3
- confidence: high for `SKILL.md`. I did not read all of `SKILL.md` beyond the grep matches. I did not search `README.md` for review text beyond the file read.
- location: `skills/moppet-director/SKILL.md:26-32`; `README.md:39-41`
- anchor: `Inspect all turnaround views plus the **eyes & parting close-up** in the Workbench Three.js viewer (`Portrait studio` lighting):`
- problem: `SKILL.md` requires a Workbench viewer inspection. A grep of `skills` for `lit_review`, `glb_yaw` and `Z up` found no mention of `lit_review.py`. The `moppet deliver` description in the README lists its own turntables and contact sheets, not the workspace review.
- fix: Add a step to `SKILL.md` and the README "Per-subject deliverables" section: run `python forma-directed/workflow/lit_review.py <deliver>/character.glb <out_dir> --gpu` and inspect the sheet before reporting the model done.
- verify: Grep `skills` and `README.md` for `lit_review`. Check that the step precedes the "done" report.

### CONV-5. moppet is not described in the workspace README or CLAUDE.md, and moppet documents no frame convention
- rule: "This folder holds the whole model workflow: `forma` ..., `forma-directed` ..., `hullyeah`, `bonedry`, `jolteon`, and `Workbench` ..." (`CLAUDE.md`). `README.md` says "One folder, five repos".
- severity: P3
- confidence: high. Both files are fully read. I did not check whether `Workbench` docs mention moppet.
- location: `C:\Users\Public\Documents\Github\model-workflow\README.md:3-12`; `C:\Users\Public\Documents\Github\model-workflow\CLAUDE.md:3-6`; `moppet/README.md:1-42`
- anchor: `Reference images in, rigged and animated game-ready models out. One folder, five repos:` (`README.md:3`)
- problem: The parent README table and CLAUDE.md do not list moppet. The moppet README does not link to `forma-directed/workflow/README.md`. It does not state the Z-up, metres, -Y front, z = 0 convention, which appears only in code comments (`src/moppet/eval/render_passes.py:137`, `src/moppet/priors/wrap_mpfb2.py:73`). moppet also has no CLAUDE.md of its own, so an agent in the parent workspace has no pointer to the rules for this project.
- fix: Add a moppet row to the parent README table. Add a "Conventions" section to `moppet/README.md` that links the workflow README and states the frame, units, naming and rest-pose rules. List the deliberate exceptions: the Alembic cm scale, and glTF being Y-up on disk.
- verify: Grep both parent files and the moppet README for `moppet` and `Z up`.

## Checked and compliant
- Axis conversions are consistent. Every reader converts glTF Y-up to Z-up as `(x, y, z)->(x, -z, y)` (`src/moppet/priors/wrap_mpfb2.py:73`, `src/moppet/stages/nricp_wrap.py:59`, `src/moppet/fit3d/full_sil_fit.py:38`). The writers use the exact inverse `(x, z, -y)` (`full_sil_fit.py:48`, `wrap_mpfb2.py:206`).
- Every Blender GLB export passes `export_yup=True`. The authored frame is Z-up, with -Y front documented at `src/moppet/eval/render_passes.py:137` and `src/moppet/wardrobe/starter_wardrobe.py:436`.
- The arms-down pose is baked into the mesh and every shape key, then applied as the new armature rest pose with `bpy.ops.pose.armature_apply(selected=False)` (`blender/pose_arms.py:91-119`). Rest pose, reference pose and bind pose agree.
- When `stance_m` is set (default 0.17 in `src/moppet/schema.py:137`), `pose_legs` measures the lowest skinned vertex and lifts the root so the soles stay on z = 0 (`blender/pose_arms.py:78-82`).
- The scene is in metres. The only scale factor in the exporters is the Alembic groom's x100 for Unreal, which is named in a comment, so it does not hit the character GLB.
- The Workbench viewer inspection step is in `skills/moppet-director/SKILL.md:26` and `:32`.
