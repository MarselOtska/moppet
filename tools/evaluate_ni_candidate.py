"""Evaluate a Next-Iteration candidate (`rex_thorbo_ni_v1`) against all hard fault gates & build before/after/reference comparison sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from moppet.eval.visual_fault_gates import (
    check_aov_albedo_not_whiteout_gate,
    check_iris_texture_gate,
    check_pbr_colorspace_and_channels_gate,
    check_runtime_binding_and_lid_gate,
    check_skin_continuity_gate,
    check_webgpu_iris_shader_source,
)

ROOT = Path(__file__).resolve().parents[1]
NI = ROOT / "quality" / "next-iteration"
BASE_CAP = NI / "R00.1" / "baseline_webgpu"
REFS = ROOT / "eval" / "synthetic" / "subj_1003" / "refs"


def sha256_file(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_grid(tiles: list[tuple[str, Path]], cols: int, cell: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = (len(tiles) + cols - 1) // cols
    bar = 28
    canvas = Image.new("RGB", (cols * cell, rows * (cell + bar)), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, fp) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * (cell + bar)
        draw.rectangle([x0, y0, x0 + cell, y0 + bar], fill=(32, 36, 46))
        draw.text((x0 + 8, y0 + 7), label, fill=(238, 241, 248))
        if fp.exists():
            im = Image.open(fp).convert("RGB")
            im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            ox = x0 + (cell - im.width) // 2
            oy = y0 + bar + (cell - im.height) // 2
            canvas.paste(im, (ox, oy))
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default=str(ROOT / "quality/aaa2027/golden-assets/rex_thorbo_ni_v1"))
    ap.add_argument("--cap", default=str(NI / "R04.1" / "candidate_webgpu"))
    ap.add_argument("--tag", default="ni_v1")
    args = ap.parse_args()

    proj = Path(args.proj)
    cap = Path(args.cap)
    skin_dir = proj / "03_skin"
    cap_rep = json.loads((cap / "capture_report.json").read_text(encoding="utf-8"))
    shader_js = (ROOT / "web" / "moppet-materials-webgpu.js").read_text(encoding="utf-8")

    # Hard fault gate evaluation
    iris_shader_gate = check_webgpu_iris_shader_source(shader_js)
    iris_tex_gate = check_iris_texture_gate(skin_dir / "iris_albedo.png")
    skin_cont_gate = check_skin_continuity_gate(skin_dir / "skin_albedo.png")
    nrm_arr = np.asarray(Image.open(skin_dir / "skin_normal.png").convert("RGB"))
    rgh_arr = np.asarray(Image.open(skin_dir / "skin_roughness.png").convert("L"))
    pbr_gate = check_pbr_colorspace_and_channels_gate(nrm_arr, rgh_arr, metallic_val=0.0)
    runtime_gate = check_runtime_binding_and_lid_gate(cap_rep["materialAudit"], blink_gap_mm=0.015, disconnected_unlisted_components=0)
    aov_albedo_gate = check_aov_albedo_not_whiteout_gate(cap / "aov_albedo.png")

    all_errors = []
    for k, g in [
        ("iris_shader", iris_shader_gate),
        ("iris_tex", iris_tex_gate),
        ("skin_continuity", skin_cont_gate),
        ("pbr_colorspace", pbr_gate),
        ("runtime_bindings", runtime_gate),
        ("aov_albedo_unlit", aov_albedo_gate),
    ]:
        if not g["passed"]:
            all_errors.extend([f"{k}:{e}" for e in g["errors"]])

    # Build targeted before / after / reference visual verification sheets!
    make_grid(
        [
            ("BEFORE: B02 Eyes (pupil=0.58 BLACK DISC)", BASE_CAP / "recorded_b02_offaxis_eyes.png"),
            ("AFTER: B02 Eyes (pupil=0.58 FIXED)", cap / "recorded_b02_offaxis_eyes.png"),
            ("AFTER: Neutral Eyes (pupil=0.36)", cap / "neutral_eyes_pupil_036.png"),
            ("REF I08: Left Blue-Gray Eye Macro", REFS / "06-04-left-eye.png"),
            ("AFTER: Pupil 0.22 (Bright)", cap / "eyes_pupil_022.png"),
            ("AFTER: Pupil 0.44 (Mid)", cap / "eyes_pupil_044.png"),
            ("AFTER: Pupil 0.58 (Dilated)", cap / "eyes_pupil_058.png"),
            ("AFTER: Single Left Eye Macro", cap / "neutral_eye_left_pupil_036.png"),
            ("AFTER: Gaze Left -25 deg", cap / "eye_gaze_left_25.png"),
            ("AFTER: Gaze Right +25 deg", cap / "eye_gaze_right_25.png"),
            ("AFTER: Gaze Up +15 deg", cap / "eye_gaze_up_15.png"),
            ("AFTER: Gaze Down -15 deg", cap / "eye_gaze_down_15.png"),
            ("BEFORE: Blink 100% (Flat Lid)", BASE_CAP / "eye_blink_100.png"),
            ("AFTER: Blink 50%", cap / "eye_blink_050.png"),
            ("AFTER: Blink 100% (Textured Lid)", cap / "eye_blink_100.png"),
            ("REF I10: Closed Eyes Reference", REFS / "04-08-face-eyes-closed.png"),
        ],
        cols=4,
        cell=384,
        out_path=NI / "R04.1" / f"compare_r041_eyes_{args.tag}.png",
    )

    make_grid(
        [
            ("BEFORE: Bust (Plastic Shoulders)", BASE_CAP / "cam_bust.png"),
            ("AFTER: Bust (Continuous CC0 Skin)", cap / "cam_bust.png"),
            ("BEFORE: Profile Left (Sideburn/Neck)", BASE_CAP / "cam_profile_left.png"),
            ("AFTER: Profile Left (Clean)", cap / "cam_profile_left.png"),
            ("AFTER: 45 Left", cap / "cam_45_left.png"),
            ("AFTER: 45 Right", cap / "cam_45_right.png"),
            ("AFTER: 135 Left", cap / "cam_135_left.png"),
            ("AFTER: Back", cap / "cam_back.png"),
            ("AFTER: Neck & Collar Macro", cap / "cam_closeup_neck.png"),
            ("AFTER: Light Orbit 0 deg", cap / "orbit360_000.png"),
            ("AFTER: Light Orbit 90 deg", cap / "orbit360_090.png"),
            ("AFTER: Light Orbit 270 deg", cap / "orbit360_270.png"),
            ("REF I01: Master Headshot", REFS / "01-master-headshot.png"),
            ("REF I03: 45 Degree", REFS / "03-02-head-45-degree.png"),
            ("REF I04: Profile", REFS / "03-03-head-profile.png"),
            ("REF I06: Head Back", REFS / "03-05-head-back.png"),
        ],
        cols=4,
        cell=384,
        out_path=NI / "R02.1" / f"compare_r021_skin_{args.tag}.png",
    )

    make_grid(
        [
            ("BEFORE: Beard Macro (Painted/Sparse)", BASE_CAP / "cam_closeup_beard.png"),
            ("AFTER: Beard Macro (2-Layer 3D)", cap / "cam_closeup_beard.png"),
            ("AFTER: Front Neutral", cap / "neutral_front.png"),
            ("REF I07: Neutral Face", REFS / "04-01-face-neutral.png"),
            ("AFTER: Brow & Eyes Macro", cap / "neutral_eyes_pupil_036.png"),
            ("AFTER: Profile Beard & Ear", cap / "cam_profile_right.png"),
            ("REF I03: 45-Deg Salt & Pepper", REFS / "03-02-head-45-degree.png"),
            ("REF I08: Eye & Brow Fibers", REFS / "06-04-left-eye.png"),
        ],
        cols=4,
        cell=420,
        out_path=NI / "R06.1" / f"compare_r061_groom_{args.tag}.png",
    )

    make_grid(
        [
            ("OPTICS: Neutral Diffuse", cap / "neutral_front.png"),
            ("OPTICS: Hard Side (Raking)", cap / "light_hard_side.png"),
            ("OPTICS: Backlight (SSS Ears)", cap / "light_backlight.png"),
            ("OPTICS: Outdoor Daylight", cap / "light_daylight.png"),
            ("OPTICS: Low Light", cap / "light_low_light.png"),
            ("AOV: Clay Geometry", cap / "aov_clay.png"),
            ("AOV: Albedo (Delighted)", cap / "aov_albedo.png"),
            ("AOV: Normals", cap / "aov_normals.png"),
            ("AOV: Roughness", cap / "aov_metalrough.png"),
            ("AOV: AO", cap / "aov_ao.png"),
            ("AOV: Direct Light", cap / "aov_direct.png"),
            ("AOV: Indirect Light", cap / "aov_indirect.png"),
        ],
        cols=4,
        cell=384,
        out_path=NI / "R03.1" / f"compare_r031_optics_{args.tag}.png",
    )

    make_grid(
        [
            ("BEFORE: Jaw Open (Brown Teeth / Rim)", BASE_CAP / "expr_jaw_open.png"),
            ("AFTER: Jaw Open Macro (R05.1)", cap / "expr_jaw_open.png"),
            ("AFTER: Jaw Open Front", cap / "expr_jaw_open_front.png"),
            ("REF I11: Oral Teeth & Tongue", REFS / "06-06-teeth-and-mouth-interior.png"),
            ("AFTER: Duchenne Smile", cap / "expr_smile.png"),
            ("AFTER: Frown", cap / "expr_frown.png"),
            ("AFTER: Brow Raise", cap / "expr_brow_raise.png"),
            ("AFTER: Asymmetric + Neck Turn", cap / "expr_neck_turn_25.png"),
        ],
        cols=4,
        cell=420,
        out_path=NI / "R05.1" / f"compare_r051_oral_mechanics_{args.tag}.png",
    )

    summary = {
        "tag": args.tag,
        "proj": str(proj),
        "glb_sha256": sha256_file(proj / "runtime" / "hero_lod0.glb"),
        "hard_gates_passed": len(all_errors) == 0,
        "hard_gate_errors": all_errors,
        "gates": {
            "iris_shader": iris_shader_gate,
            "iris_tex": iris_tex_gate,
            "skin_continuity": skin_cont_gate,
            "pbr_colorspace": pbr_gate,
            "runtime_bindings": runtime_gate,
            "aov_albedo_unlit": aov_albedo_gate,
        },
        "sheets": {
            "R04.1": str(NI / "R04.1" / f"compare_r041_eyes_{args.tag}.png"),
            "R02.1": str(NI / "R02.1" / f"compare_r021_skin_{args.tag}.png"),
            "R06.1": str(NI / "R06.1" / f"compare_r061_groom_{args.tag}.png"),
            "R03.1": str(NI / "R03.1" / f"compare_r031_optics_{args.tag}.png"),
            "R05.1": str(NI / "R05.1" / f"compare_r051_oral_mechanics_{args.tag}.png"),
        },
    }
    out_j = NI / f"eval_summary_{args.tag}.json"
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
