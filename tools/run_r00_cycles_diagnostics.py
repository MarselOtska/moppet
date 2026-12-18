"""Run Cycles R00/R03 diagnostic AOVs + per-mesh eye/mouth isolations + 360-deg light rotation and stitch contact sheets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from moppet.core.blender_runner import run_blender_script


def stitch_tiles_json(tiles_json: Path) -> Path:
    meta = json.loads(tiles_json.read_text(encoding="utf-8"))
    tiles = meta["tiles"]
    cols = int(meta["cols"])
    cell = int(meta["cell"])
    out_p = Path(meta["out_path"])
    rows = max(1, math.ceil(len(tiles) / cols))
    bar = 24
    sheet = Image.new("RGB", (cols * cell, rows * (cell + bar)), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, p_str) in enumerate(tiles):
        p = Path(p_str)
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * (cell + bar)
        sheet.paste(im, (x0, y0 + bar))
        draw.text((x0 + 6, y0 + 5), label, fill=(235, 240, 248))
    sheet.save(out_p)
    return out_p


def run_cycles_diagnostics(in_blend: Path, skin_dir: Path | None, out_dir: Path, resolution: int = 512, samples: int = 20) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_blender_script(
        "render_r00_diagnostics.py",
        {
            "in_blend": str(in_blend.resolve()),
            "skin_dir": str(skin_dir.resolve()) if skin_dir else None,
            "out_dir": str(out_dir.resolve()),
            "resolution": resolution,
            "samples": samples,
        },
        out_dir,
        factory_startup=True,
        timeout_s=360,
    )
    for tj in sorted(out_dir.glob("*.tiles.json")):
        stitch_tiles_json(tj)
    rep_p = out_dir / "_render_r00_diagnostics_out.json"
    return json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--skin-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args()
    rep = run_cycles_diagnostics(
        Path(args.blend),
        Path(args.skin_dir) if args.skin_dir else None,
        Path(args.out_dir),
        resolution=args.res,
        samples=args.samples,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
