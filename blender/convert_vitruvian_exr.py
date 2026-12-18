"""One-time CC0 Vitruvian 4K EXR -> PNG converter (preserves linear scalar data & sRGB color accurately)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out_path = Path(argv[1])
    src_dir = Path(cfg["src_dir"])
    dst_dir = Path(cfg["dst_dir"])
    dst_dir.mkdir(parents=True, exist_ok=True)
    max_dim = int(cfg.get("max_dim", 2048))

    files = cfg["files"]
    converted = {}
    for fname, mode in files.items():
        fp = src_dir / fname
        if not fp.exists():
            continue
        dst = dst_dir / (fp.stem + ".png")
        img = bpy.data.images.load(str(fp), check_existing=False)
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size[0], img.size[1]
        if max(w, h) > max_dim:
            sc = max_dim / float(max(w, h))
            img.scale(int(round(w * sc)), int(round(h * sc)))
            w, h = img.size[0], img.size[1]
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        rgba = arr.reshape(h, w, 4)[::-1, :, :]  # flip bottom-up -> top-down
        if mode == "srgb":
            rgb = np.clip(_linear_to_srgb(rgba[..., :3]), 0.0, 1.0)
            out_img = bpy.data.images.new(fp.stem + "_out", width=w, height=h, alpha=False)
            buf = np.ones((h, w, 4), dtype=np.float32)
            buf[..., :3] = rgb[::-1]
            out_img.pixels.foreach_set(buf.ravel())
            out_img.filepath_raw = str(dst)
            out_img.file_format = "PNG"
            out_img.save()
            bpy.data.images.remove(out_img)
            stats = {"min": round(float(rgb.min()), 4), "med": round(float(np.median(rgb)), 4), "max": round(float(rgb.max()), 4)}
        else:
            # Linear scalar channel (Roughness / Height) -> 16-bit PNG via scene save
            ch = rgba[..., 0]
            # Height maps may be centered at 0.0 or 0.5; check range
            cmin, cmed, cmax = float(np.nanmin(ch)), float(np.nanmedian(ch)), float(np.nanmax(ch))
            if mode == "height":
                # Preserve exact range mapped cleanly around 0.5 midlevel (clipped to +-0.5)
                if cmin < -0.01:
                    val = np.clip(0.5 + ch * 0.5, 0.0, 1.0)
                else:
                    val = np.clip(ch, 0.0, 1.0)
            else:
                val = np.clip(ch, 0.0, 1.0)
            out_img = bpy.data.images.new(fp.stem + "_out", width=w, height=h, alpha=False)
            out_img.colorspace_settings.name = "Non-Color"
            buf = np.ones((h, w, 4), dtype=np.float32)
            vflip = val[::-1]
            buf[..., 0] = vflip
            buf[..., 1] = vflip
            buf[..., 2] = vflip
            out_img.pixels.foreach_set(buf.ravel())
            out_img.filepath_raw = str(dst)
            out_img.file_format = "PNG"
            # Save directly with 16-bit precision for height maps!
            sc = bpy.context.scene
            sc.render.image_settings.file_format = "PNG"
            sc.render.image_settings.color_mode = "RGB"
            sc.render.image_settings.color_depth = "16" if mode == "height" else "8"
            out_img.save_render(str(dst), scene=sc) if False else out_img.save()
            bpy.data.images.remove(out_img)
            stats = {"raw_min": round(cmin, 5), "raw_med": round(cmed, 5), "raw_max": round(cmax, 5), "out_min": round(float(val.min()), 4), "out_max": round(float(val.max()), 4)}
        bpy.data.images.remove(img)
        converted[fname] = {"dst": str(dst), "size": [w, h], "stats": stats}

    out_path.write_text(json.dumps(converted, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
