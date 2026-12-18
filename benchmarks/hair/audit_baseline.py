# SPDX-License-Identifier: MIT
"""Fingerprint the named development assets and remeasure saved Cycles output."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from replay_baseline import ARCHIVE, BENCH, DRIVERS, ROOT, ref, sha, write_json

BASE = BENCH / "baseline"
MANIFEST = BASE / "manifest.json"
TRACKS = ("cycles", "cylindrical", "bishop")
SCRATCH = (
    Path.home()
    / ".gemini/antigravity-cli/brain/547ebf39-8f1d-4d0a-988f-7c27644d7627/scratch"
)


def read(path):
    return json.loads(path.read_bytes())


def view_inputs(case):
    if case == "thorbo_v5_hair_beard":
        base = ARCHIVE / case / "00_base"
        cameras = base / "studio_render_cfg_5view.json"
        views = {}
        for name in read(cameras)["views"]:
            masks = base / "masks_v3" / name
            views[name] = (
                SCRATCH / "rex_refs" / (name + ".png"),
                masks,
                base / "bare_renders" / ("bare_" + name + ".png"),
                base / "bare_renders" / ("bare_" + name + "_depth.npy"),
                masks / "head_silhouette.png",
            )
        return cameras, views
    generated = case == "vela_iter7_gpt26"
    if generated:
        base = ARCHIVE / "vela_gpt26_hair_refs"
        cameras = base / "cameras_6view.json"
    elif case == "vela_iter5":
        cameras = ROOT / "out/hair_v2_vela/00_base/step0_report.json"
    else:
        cameras = ARCHIVE / "thorbo/00_base/step0_report.json"
    views = {}
    for name, cam in read(cameras)["cams"].items():
        if generated:
            photo = base / "gpt26_aligned" / ("gpt26_aligned_" + name + ".png")
            masks = base / "masks_6view" / name
            fg = masks / "head_silhouette.png"
        else:
            photo = Path(cam["image_path"])
            masks = Path(cam["masks_dir"])
            fg = Path(cam["raw_masks_dir"]) / "head_silhouette.png"
        views[name] = (
            photo,
            masks,
            Path(cam["bare_png"]),
            Path(cam["bare_depth_npy"]),
            fg,
        )
    return cameras, views


def freeze():
    BASE.mkdir(exist_ok=True)
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    files = set()
    for directory in ("src/moppet", "blender", "tests/unit"):
        for ext in ("*.py", "*.cu"):
            files.update((ROOT / directory).rglob(ext))
    files.update(
        ROOT / f
        for f in (
            "pyproject.toml",
            "LICENSES.md",
            "web/moppet-materials.js",
            "docs/hair_4track_research_and_spec.md",
            "docs/hair_clumping_and_rex_parity_notes.md",
            "HAIR_ENGINE_V3_HANDOFF.md",
        )
    )
    cases = {}
    for case, driver in DRIVERS.items():
        archive = ARCHIVE / case
        cfg_file = archive / "02_track1_cycles/_track1_cycles_in.json"
        cfg = read(cfg_file)
        cameras, views = view_inputs(case)
        files.update([cameras, cfg_file, ARCHIVE / driver])
        files.update(
            Path(cfg[k])
            for k in (
                "studio_cfg_json",
                "strands_npz",
                "in_blend",
                "beard_strands_npz",
                "root_cap_npz",
            )
            if k in cfg
        )
        for pattern in (
            "*report.json",
            "*.png",
            "*.npz",
            "*.cbhair",
            "*.abc",
            "*.ply",
            "*_in.json",
        ):
            files.update(archive.rglob(pattern))
        case_views = {}
        for name, (photo, masks, bare, depth, fg) in views.items():
            labels = {
                "reference": photo,
                "hair": masks / "hair.png",
                "skin": masks / "skin.png",
                "bare": bare,
                "depth": depth,
                "foreground": fg,
            }
            files.update(labels.values())
            role = (
                "dev_validation"
                if name.startswith("03-04") and case != "vela_iter7_gpt26"
                else "observed"
            )
            case_views[name] = {"role": role, **{k: ref(p) for k, p in labels.items()}}
        cases[case] = {
            "cameras": ref(cameras),
            "cycles_config": ref(cfg_file),
            "driver": ref(ARCHIVE / driver),
            "views": case_views,
            "views_without_reference": sorted(set(cfg["view_names"]) - views.keys()),
        }
    files.update(
        ROOT / name
        for name in (
            "out/hair_v2_vela/00_base/face_fitted_ear_aligned.npz",
            "out/hair_v2_vela/00_base/canonical_scalp.npz",
            "out/hair_v3_engine/vela_gpt26_hair_refs/canonical_scalp_gpt26.npz",
            "out/hair_v3_engine/vela_gpt26_hair_refs/bare_inputs/_studio_cfg_local.json",
            "out/hair_v3_engine/thorbo/00_base/canonical_scalp.npz",
            "out/rexThorbo_bald/02_face/face_fitted.npz",
            "out/rexThorbo_bald_clean_v5/02_face/face_fitted.npz",
            "out/rexThorbo_bald_clean_v5/01_base/landmark_map.json",
            "assets/scalp/canonical_scalp_male_v2.npz",
            "out/hair_v3_engine/thorbo/00_prepare_thorbo_step0.py",
        )
    )
    files.add(SCRATCH / "polish_thorbo_v5_cycles.py")
    index = {
        ref(p): {"sha256": sha(p), "bytes": p.stat().st_size} if p.is_file() else None
        for p in sorted(files)
    }
    write_json(
        MANIFEST,
        {
            "schema": 1,
            "baseline_commit": None,
            "generation_seed": 42,
            "archived_stage_seeds": "Retain explicit per-stage seeds in hashed drivers.",
            "units": "Blender world metres, image pixels, input K/R/t in camera documents",
            "reference_rights_spdx": "NOASSERTION",
            "usage": "existing local development evaluation",
            "cases": cases,
            "files": index,
        },
    )


def verify(manifest):
    errors = []
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if expected is None:
            if path.exists():
                errors.append("formerly missing: " + name)
        elif not path.is_file() or sha(path) != expected["sha256"]:
            errors.append("missing or changed: " + name)
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Verified {sum(v is not None for v in manifest['files'].values())} file hashes."
    )


def measure(rgb, alpha, view):
    pred = np.asarray(Image.open(rgb).convert("RGB"))
    mask = cv2.imread(str(alpha), cv2.IMREAD_GRAYSCALE)
    size = (mask.shape[1], mask.shape[0])

    def load(key, flag):
        source = cv2.imread(str(ROOT / view[key]), flag)
        return cv2.resize(source, size, interpolation=cv2.INTER_AREA)

    photo = cv2.cvtColor(load("reference", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    pb, hb, sb = (
        mask / 255 > 0.35,
        load("hair", 0) / 255 > 0.5,
        load("skin", 0) / 255 > 0.5,
    )
    common = pb & hb
    depth = np.load(ROOT / view["depth"])
    bare_fg = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST) < 8.5
    ref_fg = (load("foreground", 0) / 255 > 0.5) | hb
    pred_fg = bare_fg | pb
    counts = {
        "intersection": int(common.sum()),
        "union": int((pb | hb).sum()),
        "bleed_pixels": int((pb & sb).sum()),
        "skin_pixels": int(sb.sum()),
        "foreground_intersection": int((ref_fg & pred_fg).sum()),
        "foreground_union": int((ref_fg | pred_fg).sum()),
    }

    def lab(im):
        values = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
        values[..., 0] *= 100 / 255
        values[..., 1:] -= 128
        return values

    lp, lr = lab(pred), lab(photo)
    rgb_error = (pred.astype(float) - photo) / 255
    return {
        **counts,
        "hair_iou": counts["intersection"] / max(1, counts["union"]),
        "fg_iou": counts["foreground_intersection"]
        / max(1, counts["foreground_union"]),
        "skin_bleed_pct": 100 * counts["bleed_pixels"] / max(1, counts["skin_pixels"]),
        "hair_dE_palette": float(
            np.linalg.norm(
                np.median(lp[common], axis=0) - np.median(lr[common], axis=0)
            )
        )
        if common.any()
        else None,
        "psnr_hair": -10 * np.log10(max(float(np.mean(rgb_error[common] ** 2)), 1e-6))
        if common.any()
        else None,
        "psnr_full": -10 * np.log10(max(float(np.mean(rgb_error**2)), 1e-6)),
    }


def full_sheet(directory, spec, result, output):
    columns = sorted(spec["views"].items())
    tracks = [
        (i, prefix)
        for i, prefix in enumerate(
            (
                "02_track1_cycles/track1_cycles_",
                "03_track2_gaussianhair/track2_gaussianhair_",
                "04_track3_hybrid/track3_bishop_",
            ),
            1,
        )
        if (directory / (prefix + columns[0][0] + ".png")).is_file()
    ]
    sheet = Image.new("RGB", (len(columns) * 224, (len(tracks) + 1) * 242), "#161616")
    draw = ImageDraw.Draw(sheet)
    for col, (view, data) in enumerate(columns):
        panels = [(ROOT / data["reference"], "Development reference", data["role"])]
        for i, prefix in tracks:
            values = result.get(f"track{i}_per_view", {}).get(view, {})
            score = (
                f"IoU {values['hair_iou']:.3f}"
                if "hair_iou" in values
                else "score unavailable"
            )
            panels.append((directory / (prefix + view + ".png"), TRACKS[i - 1], score))
        for row, (p, title, detail) in enumerate(panels):
            im = Image.open(p).convert("RGB")
            im.thumbnail((212, 208), Image.Resampling.LANCZOS)
            x, y = col * 224, row * 242
            sheet.paste(im, (x, y))
            draw.text((x + 3, y + 208), f"{title} | {detail}", fill="white")
            draw.text((x + 3, y + 222), view, fill="white")
    sheet.save(output)


def report(manifest, run_ids, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case, spec in manifest["cases"].items():
        archived = ARCHIVE / case
        directories = [("reported", archived)]
        replays = []
        for label in run_ids:
            root = BENCH / "runs" / label / case
            for mode in ("full", "cycles", "archive-settings"):
                status = root / mode / "status.json"
                if status.exists() and read(status)["exit_code"] == 0:
                    if mode == "full":
                        directories.append((f"full/{label}", root / mode))
                    else:
                        replays.append((mode + "/" + label, root / mode))
        for origin, directory in directories:
            data = read(next(directory.glob("*report.json")))
            if origin.startswith("full/"):
                pre = directory / "pre_polish.json"
                if pre.exists():
                    other = read(pre)
                    if "track2_per_view" in other:
                        data["track2_per_view"] = other["track2_per_view"]
                full_sheet(
                    directory,
                    spec,
                    data,
                    output / (case + "_" + directory.parents[1].name + ".png"),
                )
                for name, view in spec["views"].items():
                    curves = directory / "02_track1_cycles"
                    rows.append(
                        dict(
                            case=case,
                            track="cycles",
                            source=origin + "/pixel_recount",
                            view=name,
                            split=view["role"],
                            **measure(
                                curves / ("track1_cycles_" + name + ".png"),
                                curves / ("track1_cycles_mask_" + name + ".png"),
                                view,
                            ),
                        )
                    )
            for i, track in enumerate(TRACKS, 1):
                for view, values in data.get(f"track{i}_per_view", {}).items():
                    rows.append(
                        dict(
                            case=case,
                            track=track,
                            source=origin,
                            view=view,
                            split=spec["views"][view]["role"],
                            **values,
                        )
                    )
        tiles = []
        for name, view in sorted(spec["views"].items()):
            candidates = [("archive_rescored", archived / "02_track1_cycles")]
            candidates.extend(replays)
            images = [ROOT / view["reference"]]
            for source, directory in candidates:
                rgb = directory / ("track1_cycles_" + name + ".png")
                alpha = directory / ("track1_cycles_mask_" + name + ".png")
                comparison = {}
                for label, path in (("rgb", rgb), ("mask", alpha)):
                    original = archived / "02_track1_cycles" / path.name
                    current_values = np.asarray(Image.open(path), dtype=np.int16)
                    original_values = np.asarray(Image.open(original), dtype=np.int16)
                    delta = np.abs(current_values - original_values)
                    comparison[label + "_archive_mae_8bit"] = float(delta.mean())
                    comparison[label + "_archive_max_8bit"] = int(delta.max())
                rows.append(
                    dict(
                        case=case,
                        track="cycles",
                        source=source,
                        view=name,
                        split=view["role"],
                        **measure(rgb, alpha, view),
                        **comparison,
                    )
                )
                images.append(rgb)
            tiles.append((name, images))
        sheet = Image.new(
            "RGB", (224 * len(tiles), 32 + (232 * len(tiles[0][1]))), "#161616"
        )
        draw = ImageDraw.Draw(sheet)
        for x, (name, images) in enumerate(tiles):
            draw.text((x * 224 + 4, 4), name, fill="white")
            for y, path in enumerate(images):
                im = Image.open(path).convert("RGB")
                im.thumbnail((212, 212), Image.Resampling.LANCZOS)
                sheet.paste(im, (x * 224, 32 + y * 232))
                labels = [
                    "Development reference",
                    "Archived Cycles",
                    *(label.split("/")[0] for label, _ in replays),
                ]
                draw.text((x * 224 + 4, 32 + y * 232 + 212), labels[y], fill="white")
        sheet.save(output / (case + "_proof.png"))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"], row["track"], row["source"], row["split"]].append(row)
    summaries = []
    for (case, track, source, split), group in groups.items():
        worst = min(group, key=lambda r: r["hair_iou"])
        most_bleed = max(group, key=lambda r: r["skin_bleed_pct"])
        summary = {
            "case": case,
            "track": track,
            "source": source,
            "split": split,
            "n_views": len(group),
            "macro_iou": np.mean([r["hair_iou"] for r in group]),
            "worst_iou": worst["hair_iou"],
            "worst_iou_view": worst["view"],
            "macro_bleed_pct": np.mean([r["skin_bleed_pct"] for r in group]),
            "worst_bleed_pct": most_bleed["skin_bleed_pct"],
            "worst_bleed_view": most_bleed["view"],
            "skin_pixels": None,
            "bleed_pixels": None,
            "pooled_bleed_pct": None,
        }
        if all("skin_pixels" in r for r in group):
            denom = sum(r["skin_pixels"] for r in group)
            numer = sum(r["bleed_pixels"] for r in group)
            summary.update(
                skin_pixels=denom,
                bleed_pixels=numer,
                pooled_bleed_pct=100 * numer / denom if denom else None,
            )
        summaries.append(summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["freeze", "verify", "report"])
    parser.add_argument("run_ids", nargs="*")
    parser.add_argument("--output", type=Path, help="Required for report")
    args = parser.parse_args()
    if args.operation == "freeze":
        freeze()
    elif args.operation == "verify":
        verify(read(MANIFEST))
    else:
        if not args.output:
            parser.error("Choose a report directory with --output")
        report(read(MANIFEST), args.run_ids, args.output)
