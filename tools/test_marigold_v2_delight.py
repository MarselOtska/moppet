"""Standalone visual test for Apache-2.0 Marigold V2 single-step intrinsic albedo delighting."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from moppet.skin.marigold_v2_delight import (
    is_marigold_v2_available,
    run_marigold_v2_albedo_batch,
)


def main() -> None:
    print("is_marigold_v2_available:", is_marigold_v2_available(), flush=True)
    if not is_marigold_v2_available():
        raise SystemExit("Marigold V2 weights not yet cached!")

    ingest_root = Path("quality/aaa2027/golden-assets/rex_thorbo_ni_v1/00_ingest")
    views = ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile"]
    imgs_u8: list[np.ndarray] = []
    paths: list[Path] = []
    for vn in views:
        p = ingest_root / vn / "normalized.png"
        if not p.exists():
            p = Path("quality/next-iteration/conditioning/rex_thorbo_i01_i11") / f"{vn}.png"
        paths.append(p)
        imgs_u8.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))

    t0 = time.perf_counter()
    delit = run_marigold_v2_albedo_batch(imgs_u8, max_side=1024, preserve_high_freq_detail=0.60)
    dt = time.perf_counter() - t0

    out_dir = Path("quality/next-iteration/R02.1/marigold_v2_delight_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save cached marigold_v2_albedo.png into 00_ingest/<view>/ so bake_skin_pbr reuses it cleanly!
    tile = 512
    sheet = Image.new("RGB", (tile * 2, tile * len(views)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    stats = {}
    for idx, (vn, src_u8, alb_f) in enumerate(zip(views, imgs_u8, delit)):
        alb_u8 = np.clip(alb_f * 255.0, 0, 255).astype(np.uint8)
        cache_p = ingest_root / vn / "marigold_v2_albedo.png"
        if cache_p.parent.exists():
            Image.fromarray(alb_u8).save(cache_p)
        Image.fromarray(alb_u8).save(out_dir / f"{vn}_marigold_v2_albedo.png")

        im_src = Image.fromarray(src_u8).resize((tile, tile), Image.Resampling.LANCZOS)
        im_alb = Image.fromarray(alb_u8).resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(im_src, (0, idx * tile))
        sheet.paste(im_alb, (tile, idx * tile))
        draw.rectangle([8, idx * tile + 8, 280, idx * tile + 34], fill=(15, 18, 24))
        draw.text((16, idx * tile + 14), f"{vn} | ORIGINAL", fill=(240, 240, 245))
        draw.rectangle([tile + 8, idx * tile + 8, tile + 360, idx * tile + 34], fill=(15, 18, 24))
        draw.text((tile + 16, idx * tile + 14), f"{vn} | MARIGOLD V2 DELIGHTED", fill=(140, 245, 180))
        stats[vn] = {
            "orig_mean_rgb": [round(float(x), 4) for x in (src_u8.astype(np.float32) / 255.0).mean(axis=(0, 1))],
            "delit_mean_rgb": [round(float(x), 4) for x in alb_f.mean(axis=(0, 1))],
            "cached_at": str(cache_p),
        }

    sheet_p = out_dir / "compare_marigold_v2_delight.png"
    sheet.save(sheet_p)
    rep = {"elapsed_s": round(dt, 2), "sheet": str(sheet_p), "views": stats}
    (out_dir / "marigold_v2_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
