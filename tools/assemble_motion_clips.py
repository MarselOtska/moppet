"""Assemble deterministic 24fps WebGPU motion frame sequences into animated GIFs and 6-frame contact strips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="quality/next-iteration/R07.1/motion_clips_ni_v2")
    args = ap.parse_args()
    root = Path(args.root)
    tel_p = root / "motion_telemetry.json"
    tel = json.loads(tel_p.read_text(encoding="utf-8"))

    summary: dict[str, dict] = {}
    for seq_name, seq_data in tel.get("sequences", {}).items():
        seq_dir = root / seq_name
        frames_p = sorted(seq_dir.glob("f_*.png"))
        if not frames_p:
            continue
        imgs = [Image.open(p).convert("RGB") for p in frames_p]
        gif_p = root / f"{seq_name}_24fps.gif"
        imgs[0].save(
            gif_p,
            save_all=True,
            append_images=imgs[1:],
            duration=42,  # ~24 fps
            loop=0,
            optimize=False,
        )

        # Build 6-frame keyframe contact strip for immediate visual inspection
        n = len(imgs)
        picks = [round(i * (n - 1) / 5) for i in range(6)]
        cell = 320
        bar = 26
        strip = Image.new("RGB", (6 * cell, cell + bar), (20, 23, 29))
        draw = ImageDraw.Draw(strip)
        f_meta = seq_data.get("frames", [])
        for col, idx in enumerate(picks):
            x0 = col * cell
            draw.rectangle([x0, 0, x0 + cell, bar], fill=(32, 36, 46))
            extra = ""
            if idx < len(f_meta):
                ww = f_meta[idx].get("wrinkleWeights", [0, 0, 0])
                if any(v > 0.05 for v in ww):
                    extra = f" W=({ww[0]:.2f},{ww[1]:.2f},{ww[2]:.2f})"
            draw.text((x0 + 6, 6), f"{seq_name} f{idx:02d}{extra}", fill=(238, 241, 248))
            im = imgs[idx].copy()
            im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            strip.paste(im, (x0 + (cell - im.width) // 2, bar + (cell - im.height) // 2))
        strip_p = root / f"strip_{seq_name}.png"
        strip.save(strip_p)

        max_wrinkle = [
            max((f.get("wrinkleWeights", [0, 0, 0])[k] for f in f_meta), default=0.0)
            for k in range(3)
        ]
        summary[seq_name] = {
            "frames": n,
            "gif": str(gif_p),
            "strip": str(strip_p),
            "max_wrinkle_weights": [round(float(x), 4) for x in max_wrinkle],
        }

    out_p = root / "motion_clips_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
