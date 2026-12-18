"""Verify R04.1 iris extraction & WebGPU shader gate on true reference 06-04-left-eye.png."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image

from moppet.eval.visual_fault_gates import check_iris_texture_gate, check_webgpu_iris_shader_source
from moppet.stages.bake_skin_pbr import extract_deglared_iris

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "quality" / "next-iteration" / "R04.1"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    eye_ref = ROOT / "eval" / "synthetic" / "subj_1003" / "refs" / "06-04-left-eye.png"
    arr = extract_deglared_iris(eye_ref, size=1024)
    out_png = OUT / "iris_albedo_r041_preview.png"
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(out_png)
    tex_gate = check_iris_texture_gate(out_png)
    shader_js = (ROOT / "web" / "moppet-materials-webgpu.js").read_text(encoding="utf-8")
    shader_gate = check_webgpu_iris_shader_source(shader_js)
    print(json.dumps({"out_png": str(out_png), "tex_gate": tex_gate, "shader_gate": shader_gate}, indent=2))


if __name__ == "__main__":
    main()
