"""R00.1 — Build versioned reference-manifest.json, evaluation-profile.yaml, and quality/next-iteration/state.json."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ni = root / "quality" / "next-iteration"
    ni.mkdir(parents=True, exist_ok=True)
    crops_dir = ni / "R00.1" / "reference_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    refs_id = root / "eval" / "synthetic" / "subj_1003" / "refs"
    refs_syn = root / "eval" / "models-reference" / "rexthrobo"

    ref_specs = [
        ("I01", refs_id / "01-master-headshot.png", "identity_conditioning", "Master identity, skin tone, appearance (overrides synthetic)"),
        ("I02", refs_id / "03-01-head-front.png", "identity_conditioning", "Front landmarks, blue-gray eyes, proportions"),
        ("I03", refs_id / "03-02-head-45-degree.png", "identity_conditioning", "Three-quarter anatomy, salt-and-pepper beard, cheek structure"),
        ("I04", refs_id / "03-03-head-profile.png", "identity_conditioning", "Profile silhouette, ear helix/concha, jaw, SCM/neck"),
        ("I05", refs_id / "03-04-head-3quarter-back.png", "identity_conditioning", "Rear-side ear/jaw anatomy and neck skin continuity"),
        ("I06", refs_id / "03-05-head-back.png", "identity_conditioning", "Back-of-head and nape skin/neck tone coverage"),
        ("I07", refs_id / "04-01-face-neutral.png", "identity_conditioning", "Neutral face, blue-gray iris and close skin pore detail"),
        ("I08_EYE_L", refs_id / "06-04-left-eye.png", "identity_conditioning_macro", "High-res macro left blue-gray iris, sclera, caruncle, brow fibers"),
        ("I09_EYE_R", refs_id / "06-05-right-eye.png", "identity_conditioning_macro", "High-res macro right blue-gray iris and eyelid detail"),
        ("I10_MOUTH", refs_id / "06-06-teeth-and-mouth-interior.png", "identity_conditioning_macro", "High-res macro oral teeth/gums/tongue & lip-border beard"),
        ("I11_BLINK", refs_id / "04-08-face-eyes-closed.png", "identity_conditioning_expr", "Held closed-eye neutral blink lid skin tone and crease"),
        ("S01", refs_syn / "Photorealistic Character Reference Sheet-3.png", "synthetic_illustration_only", "AI-generated turnaround/clay/wireframe concept (never GT)"),
        ("S02", refs_syn / "Photorealistic Character Reference Sheet-4.png", "synthetic_illustration_only", "AI-generated close detail/expressions concept (iris drifted brown)"),
        ("S03", refs_syn / "Photorealistic Character Reference Sheet-5.png", "synthetic_illustration_only", "AI-generated geometry/material concept (never GT)"),
        ("S04", refs_syn / "Photorealistic Game Character Reference Sheet-2.png", "synthetic_illustration_only", "AI-generated expression/topology concept (never GT)"),
        ("S05", refs_syn / "Relaxed Blink Portrait of a Rugged Man-6.png", "synthetic_illustration_only", "AI-generated closed-eye illustration"),
        ("S06", refs_syn / "Rugged Salt-and-Pepper Portrait-1.png", "synthetic_illustration_only", "AI-generated neutral illustration"),
    ]

    entries: list[dict[str, Any]] = []
    for rid, path, role, use in ref_specs:
        exists = path.exists()
        rec: dict[str, Any] = {
            "id": rid,
            "path": str(path.resolve()),
            "exists": exists,
            "role": role,
            "use": use,
            "rights_status": "user_supplied_development_reference_only_not_unseen_test",
            "override_precedence": 1 if role.startswith("identity_conditioning") else 2,
        }
        if exists:
            im = Image.open(path)
            rec["size"] = [im.width, im.height]
            rec["sha256"] = _sha256(path)
        entries.append(rec)

    # Record B01/B02 review screenshots as external visual-only evidence not stored in local repo
    for bid, desc in (
        ("B01", "User review screenshot 2026-12-11: darker lighting, off-axis gaze (~25 deg H, 4 deg V), neck yaw (~-9 deg), pupil (~0.58), SSS (~0.58)"),
        ("B02", "User review screenshot 2026-12-11: brighter lighting showing black-disc eye defect and neck/shoulder/sideburn material discontinuity"),
    ):
        entries.append({
            "id": bid,
            "path": None,
            "exists": False,
            "role": "external_review_screenshot",
            "use": desc,
            "rights_status": "user_supplied_review_evidence_reproduced_headlessly_in_R00.1",
            "override_precedence": 3,
        })

    # Extract standardized source region crops from I01/I02/I03/I04/I08/I10 for side-by-side comparison sheets!
    def _save_crop(src: Path, box_norm: tuple[float, float, float, float], dst_name: str, out_sz: int = 512) -> str:
        im = Image.open(src).convert("RGB")
        w, h = im.size
        x0, y0, x1, y1 = int(w * box_norm[0]), int(h * box_norm[1]), int(w * box_norm[2]), int(h * box_norm[3])
        c = im.crop((x0, y0, x1, y1)).resize((out_sz, out_sz), Image.Resampling.LANCZOS)
        out = crops_dir / dst_name
        c.save(out)
        return str(out)

    source_crops = {
        "ref_front_face": _save_crop(refs_id / "03-01-head-front.png", (0.26, 0.16, 0.74, 0.68), "ref_front_face.png"),
        "ref_eyes_macro": _save_crop(refs_id / "06-04-left-eye.png", (0.18, 0.12, 0.82, 0.78), "ref_eyes_macro.png"),
        "ref_eyes_pair_I02": _save_crop(refs_id / "03-01-head-front.png", (0.34, 0.28, 0.66, 0.44), "ref_eyes_pair_I02.png"),
        "ref_beard_jaw_I03": _save_crop(refs_id / "03-02-head-45-degree.png", (0.32, 0.42, 0.72, 0.80), "ref_beard_jaw_I03.png"),
        "ref_profile_I04": _save_crop(refs_id / "03-03-head-profile.png", (0.22, 0.14, 0.74, 0.74), "ref_profile_I04.png"),
        "ref_neck_I02": _save_crop(refs_id / "03-01-head-front.png", (0.28, 0.56, 0.72, 0.92), "ref_neck_I02.png"),
        "ref_mouth_macro": _save_crop(refs_id / "06-06-teeth-and-mouth-interior.png", (0.15, 0.05, 0.85, 0.88), "ref_mouth_macro.png"),
        "ref_blink_I11": _save_crop(refs_id / "04-08-face-eyes-closed.png", (0.32, 0.25, 0.68, 0.48), "ref_blink_I11.png"),
    }

    now = datetime.now(timezone.utc).isoformat()
    ref_manifest = {
        "schema_version": "next-iteration.refs.v1",
        "frozen_at": now,
        "hierarchy_rule": "I01-I11 original identity references strictly override S01-S06 synthetic illustrations. Development identity (Rex Thorbo) is NEVER counted as unseen.",
        "independent_benchmark_library_status": "BLOCKED_EXTERNAL_LICENSED_AAA_REFERENCES_NOT_SUPPLIED",
        "references": entries,
        "source_crops": source_crops,
    }
    (ni / "reference-manifest.json").write_text(json.dumps(ref_manifest, indent=2) + "\n", encoding="utf-8")

    eval_profile = {
        "schema_version": "next-iteration.eval-profile.v1",
        "frozen_at": now,
        "scope": "head, eyes, eyelids, mouth, ears, neck, visible shoulder skin, beard, brows, lashes, vellus hair",
        "scope_exclusions": ["scalp hairstyle", "full-body certification"],
        "original_g14_thresholds": {
            "weighted_visual_mean_min": 9.0,
            "per_dimension_mean_min": 8.5,
            "per_asset_p10_min": 8.5,
            "blinded_comparable_or_better_min": 0.80,
            "automatic_acceptance_rate_min": 0.95,
            "per_asset_floor_min": 8.5,
            "per_asset_dimension_floor_min": 8.0,
            "critical_failures_max": 0,
        },
        "enhanced_2026_27_proposed_profile": {
            "status": "FROZEN_PROPOSED_TARGET_PRE_OPTIMIZATION",
            "weighted_visual_mean_min": 9.5,
            "per_dimension_mean_min": 9.0,
            "per_asset_p10_min": 9.0,
            "blinded_comparable_or_better_min": 0.95,
            "automatic_acceptance_rate_min": 0.95,
            "per_asset_floor_min": 8.5,
            "per_asset_dimension_floor_min": 8.0,
            "critical_failures_max": 0,
        },
        "hard_numerical_gates": {
            "calibrated_landmark_reproj_median_pct_iod_max": 2.0,
            "calibrated_landmark_reproj_p95_pct_iod_max": 5.0,
            "calibrated_gt_surface_median_mm_max": 1.5,
            "calibrated_gt_surface_p95_mm_max": 4.0,
            "blink_closure_residual_gap_mm_max": 0.5,
            "desktop_1440p60_whole_scene_p95_ms_max": 16.67,
            "incremental_hero_cost_p95_ms_max": 2.0,
            "hero_resident_gpu_mib_max": 256.0,
            "webgpu_max_samplers_max": 12,
        },
        "rubric_weights": {
            "identity_and_proportions": 0.12,
            "anatomical_geometry_face_neck": 0.14,
            "base_textures_and_relightability": 0.10,
            "skin_shader_lighting_response": 0.14,
            "eyes_and_eyelid_integration": 0.14,
            "mouth_and_lips": 0.08,
            "tertiary_detail": 0.08,
            "facial_animation_and_dynamic_materials": 0.15,
            "temporal_stability_and_lod_continuity": 0.05,
        },
        "data_splits_ref": "quality/aaa2027/dataset-manifest.json",
    }
    (ni / "evaluation-profile.json").write_text(json.dumps(eval_profile, indent=2) + "\n", encoding="utf-8")

    queue = [
        ("R00.1", ["G00", "G13", "G14", "G15"], []),
        ("R04.1", ["G06", "G09", "G11"], ["R00.1"]),
        ("R02.1", ["G04"], ["R04.1"]),
        ("R06.1", ["G08"], ["R02.1"]),
        ("R03.1", ["G05", "G11"], ["R06.1"]),
        ("R01.1", ["G02", "G03"], ["R03.1"]),
        ("R01.2", ["G01", "G02", "G03", "G04"], ["R01.1"]),
        ("R05.1", ["G07", "G09"], ["R01.2"]),
        ("R07.1", ["G09", "G10"], ["R05.1"]),
        ("R08.1", ["G11", "G12", "G13"], ["R07.1"]),
        ("R09.1", ["G14"], ["R08.1"]),
        ("R10.1", ["G15"], ["R09.1"]),
    ]
    state = {
        "schema_version": "next-iteration.state.v1",
        "plan": "MOPPET_AAA_2027_NEXT_ITERATION",
        "status": "IN_PROGRESS",
        "active_goal": "R00.1",
        "updated_at": now,
        "owner": "autonomous-agent",
        "reference_manifest": "quality/next-iteration/reference-manifest.json",
        "evaluation_profile": "quality/next-iteration/evaluation-profile.json",
        "goals": {
            gid: {
                "goal_id": gid,
                "original_gates": og,
                "depends_on": deps,
                "state": "IN_PROGRESS" if gid == "R00.1" else "PENDING",
                "lifecycle": "UNSTARTED" if gid != "R00.1" else "IMPLEMENTED",
                "candidate_hash": None,
                "report": None,
            }
            for gid, og, deps in queue
        },
    }
    (ni / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "refs_ingested": len(entries), "crops": len(source_crops)}, indent=2))


if __name__ == "__main__":
    main()
