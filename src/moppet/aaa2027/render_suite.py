"""Canonical offline reference render suite, contact sheets, and objective diagnostics for AAA 2027."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from moppet.aaa2027.state import repo_root, sha256_file
from moppet.core.blender_runner import run_blender_script


def _make_contact_sheet(
    items: list[tuple[str, str | Path]],
    out_path: Path,
    *,
    cols: int = 5,
    tile_px: int = 384,
) -> Path | None:
    valid = [(lbl, Path(p)) for lbl, p in items if p and Path(p).exists()]
    if not valid:
        return None
    rows = (len(valid) + cols - 1) // cols
    bar_h = 26
    sheet = Image.new("RGB", (cols * tile_px, rows * (tile_px + bar_h)), (20, 22, 27))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, fp) in enumerate(valid):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_px, r * (tile_px + bar_h)
        im = Image.open(fp).convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + bar_h))
        draw.rectangle([x0, y0, x0 + tile_px, y0 + bar_h], fill=(28, 32, 40))
        draw.text((x0 + 8, y0 + 6), lbl, fill=(235, 239, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def make_before_after_sheet(
    before_items: list[tuple[str, str | Path]],
    after_items: list[tuple[str, str | Path]],
    out_path: Path,
    *,
    tile_px: int = 384,
) -> Path | None:
    """Create a 3-row contact sheet: Before | After | Amplified 4x Abs Diff."""
    pairs = []
    after_map = {k: Path(v) for k, v in after_items if v and Path(v).exists()}
    for lbl, bp in before_items:
        bpath = Path(bp)
        if bpath.exists() and lbl in after_map:
            pairs.append((lbl, bpath, after_map[lbl]))
    if not pairs:
        return None
    cols = len(pairs)
    bar_h = 24
    sheet = Image.new("RGB", (cols * tile_px, 3 * (tile_px + bar_h)), (18, 20, 25))
    draw = ImageDraw.Draw(sheet)
    for c, (lbl, bp, ap) in enumerate(pairs):
        im_b = np.array(Image.open(bp).convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS), dtype=np.float32)
        im_a = np.array(Image.open(ap).convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS), dtype=np.float32)
        diff = np.clip(np.abs(im_a - im_b) * 4.0, 0, 255).astype(np.uint8)
        mae = float(np.mean(np.abs(im_a - im_b)) / 255.0)
        tiles = [
            (f"Before: {lbl}", Image.fromarray(im_b.astype(np.uint8))),
            (f"After: {lbl}", Image.fromarray(im_a.astype(np.uint8))),
            (f"4x Diff (MAE {mae:.4f})", Image.fromarray(diff)),
        ]
        for r, (t_lbl, t_im) in enumerate(tiles):
            x0, y0 = c * tile_px, r * (tile_px + bar_h)
            sheet.paste(t_im, (x0, y0 + bar_h))
            draw.rectangle([x0, y0, x0 + tile_px, y0 + bar_h], fill=(28, 32, 40))
            draw.text((x0 + 6, y0 + 5), t_lbl, fill=(235, 239, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def measure_relighting_responsiveness(rendered_lighting: dict[str, str]) -> dict[str, Any]:
    """Measure whether lighting actually shifts shading & backlit rim rather than baking static lighting."""
    out: dict[str, Any] = {}
    if "hard_side" in rendered_lighting and Path(rendered_lighting["hard_side"]).exists():
        img = np.array(Image.open(rendered_lighting["hard_side"]).convert("RGB"), dtype=np.float32) / 255.0
        h, w = img.shape[:2]
        # Center portrait crop (head area): left half vs right half luminance asymmetry under side key
        crop = img[int(h * 0.18) : int(h * 0.78), int(w * 0.25) : int(w * 0.75)]
        lum = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
        mid = lum.shape[1] // 2
        left_mean = float(lum[:, :mid].mean())
        right_mean = float(lum[:, mid:].mean())
        out["hard_side_lr_luminance_ratio"] = round(max(left_mean, right_mean) / max(min(left_mean, right_mean), 1e-4), 4)
        out["hard_side_lr_diff"] = round(abs(left_mean - right_mean), 4)

    if "neutral_diffuse" in rendered_lighting and "hard_side" in rendered_lighting:
        p0, p1 = Path(rendered_lighting["neutral_diffuse"]), Path(rendered_lighting["hard_side"])
        if p0.exists() and p1.exists():
            a = np.array(Image.open(p0).convert("RGB"), dtype=np.float32) / 255.0
            b = np.array(Image.open(p1).convert("RGB"), dtype=np.float32) / 255.0
            out["neutral_vs_hard_side_mae"] = round(float(np.mean(np.abs(a - b))), 4)

    if "backlight" in rendered_lighting and Path(rendered_lighting["backlight"]).exists():
        img = np.array(Image.open(rendered_lighting["backlight"]).convert("RGB"), dtype=np.float32) / 255.0
        h, w = img.shape[:2]
        # Ear/edge bands vs center cheek under strong backlighting
        ear_l = img[int(h * 0.38) : int(h * 0.56), int(w * 0.22) : int(w * 0.32)]
        ear_r = img[int(h * 0.38) : int(h * 0.56), int(w * 0.68) : int(w * 0.78)]
        ear_rgb = 0.5 * (ear_l.mean(axis=(0, 1)) + ear_r.mean(axis=(0, 1)))
        out["backlight_ear_red_over_blue"] = round(float(ear_rgb[0] / max(ear_rgb[2], 1e-4)), 4)

    return out


def inspect_asset_diagnostics(glb_path: Path, *, npz_path: Path | None = None, blend_path: Path | None = None, run_rom: bool = False) -> dict[str, Any]:
    """Run existing independent mesh_checks, export_checks (gltf_spec), and blendshape_checks."""
    root = repo_root()
    eval_dir = str(root / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)

    diag: dict[str, Any] = {
        "glb_path": str(glb_path),
        "glb_sha256": sha256_file(glb_path) if glb_path.exists() else None,
        "glb_size_mib": round(glb_path.stat().st_size / (1024 * 1024), 3) if glb_path.exists() else None,
    }

    try:
        import mesh_checks as MC

        mc = MC.check_mesh(str(glb_path))
        parts_raw = mc.get("parts", {})
        parts_list = []
        if isinstance(parts_raw, dict):
            for pname, p in parts_raw.items():
                if not isinstance(p, dict):
                    continue
                parts_list.append(
                    {
                        "name": pname,
                        "faces": p.get("manifold", {}).get("n_faces"),
                        "edge_manifold": p.get("manifold", {}).get("edge_manifold"),
                        "zero_area": p.get("manifold", {}).get("zero_area_faces"),
                        "self_intersections": p.get("intersections", {}).get("n_pairs"),
                        "uv_flipped": p.get("uv", {}).get("flipped_tris") if isinstance(p.get("uv"), dict) else None,
                    }
                )
        diag["mesh_checks"] = {
            "passed": bool(mc.get("passed")),
            "failures": mc.get("failures", []),
            "part_count": len(parts_list),
            "parts": parts_list,
        }
    except Exception as e:
        diag["mesh_checks"] = {"passed": False, "error": repr(e)}

    try:
        import export_checks as EC

        spec = EC._Validator(glb_path).run()
        diag["gltf_spec"] = {
            "ok": bool(spec.get("ok")),
            "error_count": len(spec.get("errors", [])),
            "warning_count": len(spec.get("warnings", [])),
            "errors": spec.get("errors", [])[:10],
            "stats": spec.get("stats", {}),
        }
    except Exception as e:
        diag["gltf_spec"] = {"ok": False, "error": repr(e)}

    if npz_path and npz_path.exists():
        try:
            import blendshape_checks as BC

            lmp = npz_path.parent.parent / "01_base" / "landmark_map.json"
            if not lmp.exists():
                lmp = root / "assets" / "landmark_map_mpfb2_hd_canonical.json"
            bsr = BC.check_blendshapes(
                str(npz_path),
                str(glb_path),
                landmark_map_path=str(lmp) if lmp.exists() else None,
                blend_path=str(blend_path) if blend_path and blend_path.exists() else None,
                run_rom=run_rom,
            )
            diag["blendshape_checks"] = {
                "passed": bool(bsr.get("verdict", {}).get("pass")),
                "arkit_present": bsr.get("arkit", {}).get("n_working"),
                "arkit_missing": bsr.get("arkit", {}).get("missing", []),
                "arkit_degenerate": bsr.get("arkit", {}).get("degenerate", []),
                "blink_gap_mm": bsr.get("semantics", {}).get("eyeBlink", {}).get("residual_gap_mm"),
                "skin_weights_ok": bsr.get("skin_weights", {}).get("ok"),
                "verdict": bsr.get("verdict", {}),
            }
        except Exception as e:
            diag["blendshape_checks"] = {"passed": False, "error": repr(e)}

    return diag


def run_canonical_render_suite(
    asset_path: str | Path,
    out_dir: str | Path,
    *,
    res: int = 512,
    samples: int = 32,
    expressions: list[str] | None = None,
    glb_for_diag: str | Path | None = None,
    npz_for_diag: str | Path | None = None,
    run_rom: bool = False,
) -> dict[str, Any]:
    """Run headless Cycles OptiX canonical render suite + contact sheets + asset diagnostics."""
    asset = Path(asset_path).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    run_res = run_blender_script(
        "render_aaa2027_suite.py",
        {
            "asset_path": str(asset),
            "out_dir": str(out_p),
            "res": int(res),
            "samples": int(samples),
            "expressions": list(expressions or []),
        },
        out_p,
        factory_startup=True,
        timeout_s=600,
    )
    payload = run_res.payload
    rendered = payload.get("rendered", {})

    sheets: dict[str, str] = {}
    s_light = _make_contact_sheet(list(rendered.get("lighting", {}).items()), out_p / "contact_lighting.png", cols=5)
    if s_light:
        sheets["lighting"] = str(s_light)
    s_ang = _make_contact_sheet(list(rendered.get("angles", {}).items()), out_p / "contact_angles.png", cols=4)
    if s_ang:
        sheets["angles"] = str(s_ang)
    s_pass = _make_contact_sheet(list(rendered.get("passes", {}).items()), out_p / "contact_passes.png", cols=5)
    if s_pass:
        sheets["passes"] = str(s_pass)
    if rendered.get("expressions"):
        s_expr = _make_contact_sheet(list(rendered["expressions"].items()), out_p / "contact_expressions.png", cols=5)
        if s_expr:
            sheets["expressions"] = str(s_expr)

    relight_metrics = measure_relighting_responsiveness(rendered.get("lighting", {}))

    glb_p = Path(glb_for_diag).resolve() if glb_for_diag else (asset if asset.suffix.lower() == ".glb" else asset.with_suffix(".glb"))
    npz_p = Path(npz_for_diag).resolve() if npz_for_diag else None
    blend_p = asset if asset.suffix.lower() == ".blend" else None
    asset_diag = inspect_asset_diagnostics(glb_p, npz_path=npz_p, blend_path=blend_p, run_rom=run_rom) if glb_p.exists() else {}

    summary = {
        "asset_path": str(asset),
        "backend": payload.get("backend"),
        "res": res,
        "samples": samples,
        "elapsed_s": payload.get("elapsed_s"),
        "rendered": rendered,
        "contact_sheets": sheets,
        "relighting_metrics": relight_metrics,
        "asset_diagnostics": asset_diag,
    }
    (out_p / "suite_report.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary
