"""Run all G02/G03/G06/G07/G09/G10 quantitative geometry, UV, roundtrip, eye, oral, rig, blink & wrinkle validators on rex_thorbo_ni_v1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from moppet.eval.visual_defects import (
    detect_albedo_neck_and_eye_defects,
    detect_zone_mask_alignment,
)
from moppet.geometry.anatomy_master import check_mesh_integrity_arrays
from moppet.geometry.uv_bake import validate_glb_roundtrip, validate_uv_layout
from moppet.rig.aaa2027_validators import (
    validate_dynamic_wrinkle_system,
    validate_eye_gaze_assembly,
    validate_facial_neck_rig,
    validate_oral_assembly,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default=str(ROOT / "quality" / "aaa2027" / "golden-assets" / "rex_thorbo_ni_v1"))
    ap.add_argument("--out", default=str(ROOT / "quality" / "next-iteration" / "ni_v1_qa_validation.json"))
    args = ap.parse_args()
    PROJ = Path(args.proj)
    OUT = Path(args.out)
    pred = np.load(PROJ / "02_face" / "face_fitted.npz")
    base_man = json.loads((PROJ / "01_base" / "base_manifest.json").read_text(encoding="utf-8"))
    glb_p = PROJ / "03_skin" / "skin_baked.glb"
    lod0_p = PROJ / "runtime" / "hero_lod0.glb"

    integ = check_mesh_integrity_arrays(pred["verts"], pred["faces"])
    uv = validate_uv_layout(pred["tri_uvs"], head_weight=pred["head_weight"], faces=pred["faces"], tex_size=4096)
    rt = validate_glb_roundtrip(glb_p, expected_verts=pred["verts"])
    g06 = validate_eye_gaze_assembly(lod0_p)
    g07 = validate_oral_assembly(lod0_p)
    g09 = validate_facial_neck_rig(lod0_p, eye_sockets=base_man.get("eye_sockets"))
    g10 = validate_dynamic_wrinkle_system(PROJ / "03_skin")
    vd_zone = detect_zone_mask_alignment(PROJ / "03_skin" / "skin_zone_mask.png")
    vd_alb = detect_albedo_neck_and_eye_defects(PROJ / "03_skin" / "skin_albedo.png", PROJ / "03_skin" / "skin_roughness.png")
    fh = json.loads((PROJ / "03_skin" / "_apply_skin_pbr_out.json").read_text(encoding="utf-8")).get("facial_hair", {})

    res = {
        "project": str(PROJ),
        "all_passed": bool(
            integ["passed"]
            and uv["passed"]
            and rt["passed"]
            and g06["passed"]
            and g07["passed"]
            and g09["passed"]
            and g10["passed"]
            and vd_zone["passed"]
            and vd_alb["passed"]
        ),
        "g02_mesh_integrity": integ,
        "g03_uv_layout": uv,
        "g03_glb_roundtrip": rt,
        "g06_eye_gaze": g06,
        "g07_oral": g07,
        "g09_facial_neck_rig": g09,
        "g10_dynamic_wrinkles": g10,
        "visual_defects_zone": vd_zone,
        "visual_defects_albedo": vd_alb,
        "r06_facial_hair": fh,
    }
    OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": res["all_passed"],
        "integ": integ["passed"],
        "uv": uv["passed"],
        "roundtrip": rt["passed"],
        "g06_eye": g06["passed"],
        "g07_oral": g07["passed"],
        "g07_teeth_bleed": g07.get("neutral_teeth_bleed_verts"),
        "g09_rig": g09["passed"],
        "g09_blink_gap_mm": g09.get("blink_closure_residual_gap_mm"),
        "g10_wrinkles": g10["passed"],
        "vd_zone": vd_zone["passed"],
        "vd_alb": vd_alb["passed"],
        "beard_tris": fh.get("tris"),
    }, indent=2))


if __name__ == "__main__":
    main()
