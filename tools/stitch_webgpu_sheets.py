"""Stitch WebGPU diagnostic captures into clean labeled contact sheets for R01-R07 visual inspection."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def _stitch(out_path: Path, items: list[tuple[str, Path]], cols: int, tile: int = 384) -> Path | None:
    present = [(lbl, p) for lbl, p in items if p.exists()]
    if not present:
        return None
    rows = (len(present) + cols - 1) // cols
    bar = 28
    sheet = Image.new("RGB", (cols * tile, rows * (tile + bar)), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, p) in enumerate(present):
        r, c = divmod(idx, cols)
        im = Image.open(p).convert("RGB")
        # Center-crop square cleanly if needed
        w, h = im.size
        if w != h:
            s = min(w, h)
            x0, y0 = (w - s) // 2, (h - s) // 2
            im = im.crop((x0, y0, x0 + s, y0 + s))
        im = im.resize((tile, tile), Image.Resampling.LANCZOS)
        x = c * tile
        y = r * (tile + bar)
        sheet.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + tile, y + bar], fill=(28, 31, 38))
        draw.text((x + 8, y + 6), lbl, fill=(235, 238, 244))
    sheet.save(out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir).resolve()

    groups = {
        "contact_webgpu_aovs.png": (4, [
            ("Lit Neutral", d / "aov_lit_neutral.png"),
            ("Direct Lighting", d / "aov_direct_lighting.png"),
            ("Indirect Lighting", d / "aov_indirect_lighting.png"),
            ("Clay", d / "aov_clay.png"),
            ("Albedo", d / "aov_albedo.png"),
            ("Normals", d / "aov_normals.png"),
            ("Roughness", d / "aov_metalrough.png"),
            ("AO", d / "aov_ao.png"),
            ("Sampler Heatmap", d / "aov_sampler-heatmap.png"),
            ("PBR Validator", d / "aov_pbr-validator.png"),
            ("Wireframe", d / "aov_wireframe.png"),
            ("Mesh ID", d / "aov_mesh_id.png"),
        ]),
        "contact_webgpu_eyes_mouth.png": (4, [
            ("Eye All", d / "iso_eye_all.png"),
            ("Eye No Occlusion", d / "iso_eye_no_occlusion.png"),
            ("Eye No Tearline", d / "iso_eye_no_tearline.png"),
            ("Eye No Lashes", d / "iso_eye_no_lashes.png"),
            ("Blink Full (1.0)", d / "iso_eye_blink_closeup.png"),
            ("Blink Partial (0.5)", d / "iso_eye_partial_blink_closeup.png"),
            ("Squint", d / "iso_eye_squint_closeup.png"),
            ("Gaze Left -25d", d / "iso_eye_gaze_left_25.png"),
            ("Gaze Right +25d", d / "iso_eye_gaze_right_25.png"),
            ("Gaze Up +15d", d / "iso_eye_gaze_up_15.png"),
            ("Gaze Down -15d", d / "iso_eye_gaze_down_15.png"),
            ("Mouth Jaw Open", d / "iso_mouth_jaw_open_lit.png"),
        ]),
        "contact_webgpu_angles_lights.png": (5, [
            ("Front Neutral", d / "aov_lit_neutral.png"),
            ("45 Left", d / "angle_45_left.png"),
            ("45 Right", d / "angle_45_right.png"),
            ("Profile Left", d / "angle_profile_left.png"),
            ("Profile Right", d / "angle_profile_right.png"),
            ("Back", d / "angle_back.png"),
            ("Hard Side", d / "light_hard_side.png"),
            ("Backlight SSS", d / "light_backlight.png"),
            ("Outdoor Daylight", d / "light_daylight.png"),
            ("Dim Low-Light", d / "light_low_light.png"),
        ]),
        "contact_webgpu_expressions.png": (4, [
            ("Neutral", d / "aov_lit_neutral.png"),
            ("Blink", d / "iso_eye_blink_closeup.png"),
            ("Smile (Duchenne)", d / "expr_smile.png"),
            ("Frown", d / "expr_frown.png"),
            ("Brow Raise", d / "expr_brow_raise.png"),
            ("Asymmetric", d / "expr_asymmetric.png"),
            ("Jaw Open", d / "expr_jaw_open.png"),
            ("Neck Turn +25d", d / "expr_neck_turn.png"),
        ]),
        "contact_webgpu_light360.png": (4, [
            (f"Light {deg} deg", d / f"light360_{deg:03d}.png")
            for deg in (0, 45, 90, 135, 180, 225, 270, 315)
        ]),
    }

    written = []
    for fname, (cols, items) in groups.items():
        res = _stitch(d / fname, items, cols=cols)
        if res is not None:
            written.append(str(res))
    print("\n".join(written))


if __name__ == "__main__":
    main()
