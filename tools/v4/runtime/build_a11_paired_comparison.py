"""Build lossless paired A11.3b (a1502af) vs A11.4 eye/mouth/beard/blink/raking visual comparison sheet.

Reads exact A11.3b baseline PNGs straight from git object `a1502af` (preserving git history untouched)
and tiles them beside the new A11.4 captures at identical camera framing, including held full-blink (1.0)
and Codex's requested hard raking side-light (`hard_side`, zero extra fill) macro.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
REX_CAP = REPO_ROOT / "quality" / "aaa2027" / "v4" / "runtime" / "a11_preint" / "captures"
VELA_CAP = REPO_ROOT / "quality" / "aaa2027" / "v4" / "runtime" / "a11_vela_marr" / "captures"
OUT_PATH = REX_CAP / "a11_4_vs_a11_3b_paired_comparison.png"
BASELINE_REV = "a1502af"


def _load_git_png(rev: str, rel_path: str) -> Image.Image | None:
    proc = subprocess.run(
        ["git", "show", f"{rev}:{rel_path}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


def _fit_tile(img: Image.Image, size: int = 512, label: str = "") -> Image.Image:
    tile = img.resize((size, size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(tile)
    bar_h = 26
    draw.rectangle([0, 0, size, bar_h], fill=(18, 20, 24))
    draw.text((8, 6), label, fill=(240, 244, 248))
    return tile


def main() -> None:
    rows: list[tuple[str, Image.Image, Image.Image]] = []
    specs = [
        (
            "Rex Eyes & Skin Meso-Detail (Neutral)",
            "quality/aaa2027/v4/runtime/a11_preint/captures/a11_closeup_eyes.png",
            REX_CAP / "a11_closeup_eyes.png",
        ),
        (
            "Rex Mouth Open (viseme_aa — Teeth & Tongue)",
            "quality/aaa2027/v4/runtime/a11_preint/captures/a11_mouth_viseme_aa.png",
            REX_CAP / "a11_mouth_viseme_aa.png",
        ),
        (
            "Rex Beard / Philtrum / Lips Macro",
            "quality/aaa2027/v4/runtime/a11_preint/captures/a11_closeup_beard.png",
            REX_CAP / "a11_closeup_beard.png",
        ),
        (
            "Rex Held Full Blink (1.0)",
            "quality/aaa2027/v4/runtime/a11_preint/captures/a11_closeup_eyes_blink.png",
            REX_CAP / "a11_closeup_eyes_blink.png",
        ),
        (
            "Vela Marr Eyes & Supraorbital Brow Macro",
            "quality/aaa2027/v4/runtime/a11_vela_marr/captures/vela_closeup_eyes.png",
            VELA_CAP / "vela_closeup_eyes.png",
        ),
    ]

    tile_sz = 512
    for title, git_rel, cur_path in specs:
        assert cur_path.is_file(), f"Missing A11.4 capture: {cur_path}"
        im_after = Image.open(cur_path).convert("RGB")
        im_before = _load_git_png(BASELINE_REV, git_rel)
        if im_before is None:
            im_before = Image.new("RGB", (tile_sz, tile_sz), (40, 42, 48))
        rows.append((title, im_before, im_after))

    # Bottom row: Rex Hard Raking Side-Light (zero extra fill) vs Vela Held Full Blink (1.0)
    rex_raking = REX_CAP / "a11_closeup_eyes_raking.png"
    vela_blink = VELA_CAP / "vela_closeup_eyes_blink.png"
    assert rex_raking.is_file() and vela_blink.is_file(), "Missing raking or Vela blink captures"
    im_rk = Image.open(rex_raking).convert("RGB")
    im_vb = Image.open(vela_blink).convert("RGB")

    pad = 8
    cols = 2
    n_rows = len(rows) + 1
    sheet_w = cols * tile_sz + (cols + 1) * pad
    sheet_h = n_rows * tile_sz + (n_rows + 1) * pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (28, 30, 34))

    for ri, (title, im_b, im_a) in enumerate(rows):
        y = pad + ri * (tile_sz + pad)
        t_left = _fit_tile(im_b, tile_sz, f"A11.3b ({BASELINE_REV}) | {title}")
        t_right = _fit_tile(im_a, tile_sz, f"A11.4 (BC7+Optics) | {title}")
        canvas.paste(t_left, (pad, y))
        canvas.paste(t_right, (pad * 2 + tile_sz, y))

    y_last = pad + len(rows) * (tile_sz + pad)
    canvas.paste(_fit_tile(im_rk, tile_sz, "A11.4 | Rex Hard Raking Side-Light (No Extra Fill)"), (pad, y_last))
    canvas.paste(_fit_tile(im_vb, tile_sz, "A11.4 | Vela Held Full Blink (1.0)"), (pad * 2 + tile_sz, y_last))

    canvas.save(OUT_PATH, format="PNG", compress_level=6)
    print(f"Saved paired comparison sheet: {OUT_PATH} ({sheet_w}x{sheet_h})")


if __name__ == "__main__":
    main()
