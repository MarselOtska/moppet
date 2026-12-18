"""Convert remaining CC0 Vitruvian 4K EXR skin/age/iris/sclera maps to PNG once."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from moppet.core.paths import find_blender

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".cache" / "vitruvian_cc0" / "textures" / "4K"
DST = ROOT / ".cache" / "vitruvian_cc0" / "textures" / "4K_png"


def main() -> None:
    cfg = {
        "src_dir": str(SRC),
        "dst_dir": str(DST),
        "max_dim": 2048,
        "files": {
            "Light_Skin_Color.1001.exr": "srgb",
            "Light_Skin_Color.1002.exr": "srgb",
            "Light_Skin_Color.1003.exr": "srgb",
            "Light_Skin_Color.1004.exr": "srgb",
            "Dark_Skin_Color.1001.exr": "srgb",
            "Dark_Skin_Color.1002.exr": "srgb",
            "Dark_Skin_Color.1003.exr": "srgb",
            "Dark_Skin_Color.1004.exr": "srgb",
            "Skin_Age_Height.1002.exr": "height",
            "Skin_Age_Height.1003.exr": "height",
            "Skin_Age_Height.1004.exr": "height",
            "Iris_Height.1007.exr": "height",
            "Sclera_Height.1005.exr": "height",
        },
    }
    cfg_path = DST / "_convert_extra_cfg.json"
    out_path = DST / "_convert_extra_out.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    blender = find_blender()
    cmd = [
        str(blender),
        "--background",
        "--factory-startup",
        "--python",
        str(ROOT / "blender" / "convert_vitruvian_exr.py"),
        "--",
        str(cfg_path),
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Blender convert failed ({res.returncode}): {res.stderr[-800:]}")
    print(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
