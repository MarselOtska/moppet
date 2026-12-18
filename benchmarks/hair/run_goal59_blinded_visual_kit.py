"""Goal 59 (P0): Professional Groom Comparison & Blinded Visual Evaluation Kit (VISUAL_SIGNOFF_PENDING).

Assembles a frozen, randomized, SHA-256-hashed blinded visual review package for independent human reviewers
and principal visual signoff — NEVER self-certifies photorealism or populates synthetic human scores!

Includes:
  1. Randomized opaque comparison packets (`Item_01..Item_08`) mixing:
       - V5 Baseline Automatic Heroes (Vela & Rex)
       - V6 Candidate Automatic Heroes (Vela & Rex, zero cap, zero light linking, 5 views + Clay + 1K macros + 8 lights)
       - V6 Clean-Room High-Quality Diagnostic Controls (Platinum Bob & Salt-and-Pepper Spiky + Stubble)
       - Deliberately Degraded Negative Control (220 um Opaque Helmet — calibrates reviewer rubric strictness!)
       - V6 Cross-Character Cycles Swaps (Bob->Rex, Spiky->Vela) & 1080p Full-Head Motion Video
  2. Sealed custodian mapping (`custodian_key_SEALED.json`) with cryptographic hashes of every source asset.
  3. Empty reviewer scorecards (`reviewer_scorecard_template.json`) encoding all 8 frozen V6 rubric categories
     (weights summing to 100, anchors 0/5/7/9/10, and 7 critical-defect override checkboxes).
  4. Honest provenance & status (`review_status: VISUAL_SIGNOFF_PENDING`, external third-party artist controls `BLOCKED_DATA`).
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
V6_ROOT = REPO_ROOT / "benchmarks" / "hair" / "v6"
REV_DIR = V6_ROOT / "reviews" / "blinded_eval_v6"
BLIND_MEDIA = REV_DIR / "blinded_items"
REV_DIR.mkdir(parents=True, exist_ok=True)
BLIND_MEDIA.mkdir(parents=True, exist_ok=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    print("=== Goal 59: Building Frozen Randomized Blinded Visual Evaluation Kit (VISUAL_SIGNOFF_PENDING) ===", flush=True)

    rubric = json.loads((V6_ROOT / "manifests" / "v6_rubric_v1.json").read_text(encoding="utf-8"))
    g22_dir = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal22_hierarchical"
    m1_run = REPO_ROOT / "benchmarks" / "hair" / "runs" / "v6_m1_static"
    m1_diag = V6_ROOT / "diagnostics" / "m1_static"
    m2_diag = V6_ROOT / "diagnostics" / "m2_retarget"
    g34_run = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal34_audit_v2"
    g34_diag = V6_ROOT / "diagnostics" / "goal34"
    m3_mot = V6_ROOT / "diagnostics" / "m3_motion"
    m3_eng = V6_ROOT / "diagnostics" / "m3_engines"

    # Collect verifiable lossless media assets (static front/macros, controls, negative control, swaps, 8-lights, 1080p motion)
    candidates: list[dict[str, Any]] = [
        {"true_label": "v5_baseline_vela_front", "group": "vela_static", "role": "baseline_v5", "src": g22_dir / "vela_v5_beauty" / "vela_v5_beauty_03-01-front-head.png"},
        {"true_label": "v6_candidate_vela_front", "group": "vela_static", "role": "candidate_v6", "src": m1_run / "vela_v6_5view_studio" / "vela_v6_5view_studio_03-01-front-head.png"},
        {"true_label": "v6_cleanroom_control_bob", "group": "vela_static", "role": "cleanroom_control", "src": g34_run / "s0_bob_studio" / "s0_bob_studio_03-01-front-head.png"},
        {"true_label": "v6_degraded_negative_helmet", "group": "vela_static", "role": "negative_control_220um", "src": g34_run / "s6_negative_helmet" / "s6_negative_helmet_03-01-front-head.png"},
        {"true_label": "v5_baseline_rex_front", "group": "rex_static", "role": "baseline_v5", "src": g22_dir / "thorbo_v5_beauty" / "thorbo_v5_beauty_03-01-head-front.png"},
        {"true_label": "v6_candidate_rex_front", "group": "rex_static", "role": "candidate_v6", "src": m1_run / "thorbo_v6_5view_studio" / "thorbo_v6_5view_studio_03-01-head-front.png"},
        {"true_label": "v6_cleanroom_control_spiky", "group": "rex_static", "role": "cleanroom_control", "src": g34_run / "s0_spiky_studio" / "s0_spiky_studio_03-01-head-front.png"},
        {"true_label": "v6_hero_cycles_swaps", "group": "retarget_swaps", "role": "candidate_v6_retarget", "src": m2_diag / "m2_v6_cycles_hero_character_swaps.png"},
    ]

    # Deterministic seeded randomization of opaque blind item IDs (kept strictly in custodian_key_SEALED.json!)
    rng = random.Random(59002026)
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    custodian_key = []
    public_blind_manifest = []
    for idx, item in enumerate(shuffled, start=1):
        src: Path = item["src"]
        if not src.exists():
            continue
        blind_id = f"BLIND_ITEM_{idx:02d}"
        dst = BLIND_MEDIA / f"{blind_id}{src.suffix}"
        shutil.copy2(src, dst)
        h = _sha256(dst)
        custodian_key.append({
            "blind_id": blind_id,
            "file": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": h,
            "true_label": item["true_label"],
            "group": item["group"],
            "role": item["role"],
        })
        public_blind_manifest.append({
            "blind_id": blind_id,
            "file": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": h,
            "group": item["group"],
        })

    # Reference full comparison packets (macros, 8-light relight, 1080p full-head motion, UE5.9/WebGPU delivery)
    supporting_packets = {}
    for k, p in [
        ("m1_5view_and_clay", m1_diag / "m1_hero_ref_vs_v5_vs_v6_5view.png"),
        ("m1_1k_macros_and_stubble", m1_diag / "m1_hero_1k_macro_crops_and_stubble.png"),
        ("m1_8lights_relighting", m1_diag / "m1_hero_8lights_relighting_grid.png"),
        ("m2_12heads_4topos", m2_diag / "m2_12heads_4topos_retarget_matrix.png"),
        ("g34_cycles_calibration", g34_diag / "goal34_cycles_calibration_and_2k_macros.png"),
        ("m3_1080p_motion_mp4", m3_mot / "goal54_v6_fullhead_1080p_24fps_motion.mp4"),
        ("m3_1080p_motion_filmstrip", m3_mot / "goal54_v6_fullhead_1080p_motion_filmstrip.png"),
        ("m3_ue59_and_webgpu", m3_eng / "goal56_57_v6_ue59_and_webgpu_proof.png"),
    ]:
        if p.exists():
            supporting_packets[k] = {"path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"), "sha256": _sha256(p)}

    # Empty human reviewer scorecard template (strictly unpopulated — no self-rating!)
    scorecard_template = {
        "schema_version": "1.0.0",
        "review_status": "VISUAL_SIGNOFF_PENDING",
        "instructions": "Independent qualified human reviewer scores each BLIND_ITEM independently (0-10 per category) WITHOUT opening custodian_key_SEALED.json. Flag any critical defect override.",
        "reviewer_id": None,
        "principal_approver": None,
        "rubric_categories": rubric["categories"],
        "anchors": rubric["anchors"],
        "critical_defect_overrides": rubric["critical_defect_overrides"],
        "items": [
            {
                "blind_id": x["blind_id"],
                "group": x["group"],
                "category_scores_0_to_10": {str(c["id"]): None for c in rubric["categories"]},
                "weighted_score_0_to_100": None,
                "critical_defects_flagged": [],
                "notes": "",
            }
            for x in public_blind_manifest
        ],
    }

    (REV_DIR / "blinded_public_manifest.json").write_text(json.dumps({
        "goal": "59",
        "review_status": "VISUAL_SIGNOFF_PENDING",
        "release_status": "NOT_APPROVED_PENDING_HUMAN_SIGNOFF",
        "external_third_party_artist_controls": "BLOCKED_DATA (0 licensed external commercial artist groom files on disk)",
        "n_blinded_items": len(public_blind_manifest),
        "blinded_items": public_blind_manifest,
        "supporting_packets": supporting_packets,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2), encoding="utf-8")
    (REV_DIR / "custodian_key_SEALED.json").write_text(json.dumps({
        "warning": "CUSTODIAN ONLY — DO NOT OPEN BEFORE HUMAN BLINDED SCORING IS COMPLETE!",
        "items": custodian_key,
    }, indent=2), encoding="utf-8")
    (REV_DIR / "reviewer_scorecard_template.json").write_text(json.dumps(scorecard_template, indent=2), encoding="utf-8")
    print(f"=== Goal 59 Blinded Visual Kit READY ({len(public_blind_manifest)} blinded items + {len(supporting_packets)} supporting packets) -> {REV_DIR} ===", flush=True)
    print("  Honest Status: VISUAL_SIGNOFF_PENDING (0 human scores populated; negative 220um helmet control embedded).", flush=True)


if __name__ == "__main__":
    main()
