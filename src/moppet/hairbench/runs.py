"""Benchmark runs: reconstruct a groom from a case, render every view, score it, and write the run folder.

Run folder (``benchmarks/hair/runs/<run-id>/<case>/``)::

    config.json  environment.json  commands.txt  metrics.json  per_view.csv  proof_sheet.jpg
    groom.npz + groom.json                       (reconstruction runs)
    views/coverage_<view>.png, coverage_alpha_<view>.npy
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hairbench.camera import Camera
from moppet.hairbench.cases import ALLOWED_SPLITS, load_bare_depth, load_case, load_view_reference
from moppet.hairbench.envinfo import collect_environment
from moppet.hairbench.evaluate import evaluate_view, summarize_views
from moppet.hairbench import metrics as M
from moppet.hairbench.extent import radial_extent_error
from moppet.hairbench.render import CoverageSettings, render_strand_coverage, render_strand_depth
from moppet.hairbench.replay import RUNS_REL
from moppet.hairbench.report import comparison_sheet, per_view_rows, write_csv


def run_dir_for(run_id: str, case_name: str, *, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else package_root()) / RUNS_REL / run_id / case_name


def evaluate_strands(
    case: dict,
    strands: np.ndarray,
    out_dir: Path,
    *,
    run_id: str,
    fit_views: Sequence[str],
    settings: CoverageSettings = CoverageSettings(),
    backend_label: str = "coverage",
    title: str | None = None,
    root: Path | None = None,
) -> dict:
    """Render ``strands`` in every view of ``case`` with the coverage renderer and score each view.

    Views in ``fit_views`` are pooled as ``fit``; every other view of the case as ``dev_validation``.
    """
    root = Path(root) if root is not None else package_root()
    for vn, v in case["views"].items():
        if v["split"] not in ALLOWED_SPLITS:
            raise ValueError(f"view {vn!r} has split {v['split']!r}; only {ALLOWED_SPLITS} views may be scored here")
    for vn in fit_views:
        if vn not in case["views"] or case["views"][vn]["split"] != "fit":
            raise ValueError(f"{vn!r} is not a fit view of case {case['name']!r}, so no reconstruction can have been fitted to it")
    out_dir = Path(out_dir)
    (out_dir / "views").mkdir(parents=True, exist_ok=True)
    refs, renders, alphas, results = {}, {}, {}, {}
    for vn, v in case["views"].items():
        cam = Camera.from_view(v)
        ref = load_view_reference(case, vn, root=root)
        bare = cv2.cvtColor(cv2.resize(cv2.imread(str(root / v["bare_image"]), cv2.IMREAD_COLOR), (cam.width, cam.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        out = render_strand_coverage(strands, cam, load_bare_depth(case, vn, root=root), settings=settings, background_rgb=bare)
        cv2.imwrite(str(out_dir / "views" / f"{backend_label}_{vn}.png"), cv2.cvtColor(out["rgb"], cv2.COLOR_RGB2BGR))
        np.save(out_dir / "views" / f"{backend_label}_alpha_{vn}.npy", out["alpha"].astype(np.float16))
        refs[vn], renders[vn], alphas[vn] = ref, out["rgb"], out["alpha"]
        results[vn] = evaluate_view(out["rgb"], out["alpha"], ref)
        if v.get("gt_hair_depth"):
            gt_depth = np.load(root / v["gt_hair_depth"])
            pred_depth = render_strand_depth(strands, cam, load_bare_depth(case, vn, root=root), settings=settings)["depth"]
            both = (out["alpha"] > 0.5) & (ref.ref_hair > 0.5) & np.isfinite(gt_depth) & np.isfinite(pred_depth)
            results[vn]["depth"] = M.depth_error_mm(pred_depth, gt_depth, both)
    fit = [v for v in case["views"] if v in set(fit_views)]
    left_out = [v for v, d in case["views"].items() if d["split"] == "fit" and v not in set(fit_views)]
    dev = [v for v, d in case["views"].items() if d["split"] == "dev_validation"]
    splits = {**{v: "fit" for v in fit}, **{v: "fit_left_out" for v in left_out}, **{v: "dev_validation" for v in dev}}
    summary = summarize_views(results, fit_views=fit, dev_validation_views=dev, left_out_views=left_out)
    write_csv(per_view_rows(results, splits=splits, run=run_id, case=case["name"], backend=backend_label), out_dir / "per_view.csv")
    sheet = comparison_sheet(refs, renders, alphas, results, splits=splits, title=title or f"{run_id} / {case['name']} / {backend_label}")
    cv2.imwrite(str(out_dir / "proof_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    scored = {"backend": backend_label, "render_settings": asdict(settings), "splits": splits, "per_view": results, "summary": summary}
    truth = (case.get("synthetic") or {}).get("ground_truth_strands")
    if truth:
        with np.load(root / truth) as z:
            scored["extent"] = radial_extent_error(np.asarray(strands).reshape(-1, 3), z["strands"].reshape(-1, 3), case["head_center"])
    return scored


def _write_run_files(out_dir: Path, config: dict, metrics: dict) -> None:
    (out_dir / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (out_dir / "environment.json").write_text(json.dumps(collect_environment(), indent=1), encoding="utf-8")
    (out_dir / "commands.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")


def summary_line(case_name: str, label: str, summary: dict) -> str:
    parts = []
    for split in ("fit", "fit_left_out", "dev_validation"):
        b = summary.get(split)
        if not b or not b["views"]:
            continue
        parts.append(
            f"{split} n={len(b['views'])}: IoU {b['hair_iou']['mean_of_views']:.3f} (worst {b['hair_iou']['worst']:.3f})"
            f" skin {100 * b['skin_false_hair']['pooled']:.2f}% (worst {100 * b['skin_false_hair']['worst']:.2f}%)"
            f" out {100 * b['hair_outside_target']['pooled']:.1f}% F@2px {b['boundary.f_score']['mean_of_views']:.3f}"
            f" |sil| {b['silhouette.median_abs_mm']['mean_of_views']:.1f}/{b['silhouette.p95_abs_mm']['mean_of_views']:.1f} mm"
        )
    return f"[{case_name} {label}] " + " || ".join(parts) + f" || gap {summary['gap']['hair_iou_fit_minus_dev_validation']:.3f}"


def reconstruct_and_evaluate(case_path: Path | str, run_id: str, *, fit_views: Sequence[str] | None = None, settings: CoverageSettings = CoverageSettings(), overrides: dict[str, str] | None = None) -> dict:
    from moppet.hair.groom import save_groom, validate_groom
    from moppet.hair.pipeline_v3 import reconstruct_groom

    case = load_case(case_path)
    fit = list(fit_views) if fit_views else [v for v, d in case["views"].items() if d["split"] == "fit"]
    out_dir = run_dir_for(run_id, case["name"])
    if out_dir.exists():
        raise RuntimeError(f"run folder already exists: {out_dir}")
    out_dir.mkdir(parents=True)
    t0 = time.perf_counter()
    groom, _extras = reconstruct_groom(case, fit, overrides=overrides)
    reconstruct_s = round(time.perf_counter() - t0, 1)
    save_groom(groom, out_dir / "groom")
    ev = evaluate_strands(case, groom.strands, out_dir, run_id=run_id, fit_views=fit, settings=settings)
    metrics = {"case": case["name"], "run_id": run_id, "fit_views": fit, "fit_views_source": "the reconstruction in this run", "metric_spec_version": M.METRIC_SPEC_VERSION, "groom_problems": validate_groom(groom), "reconstruct_s": reconstruct_s, "timings": groom.meta["timings"], **ev}
    _write_run_files(out_dir, {"case": str(case_path), "fit_views": fit, "reconstruction": groom.meta["config"], "coverage": asdict(settings)}, metrics)
    print(summary_line(case["name"], run_id, ev["summary"]), flush=True)
    return metrics


def evaluate_strands_file(case_path: Path | str, strands_npz: Path | str, run_id: str, *, fit_views: Sequence[str] | None = None, key: str = "strands", settings: CoverageSettings = CoverageSettings()) -> dict:
    case = load_case(case_path)
    fit = list(fit_views) if fit_views else [v for v, d in case["views"].items() if d["split"] == "fit"]
    out_dir = run_dir_for(run_id, case["name"])
    if out_dir.exists():
        raise RuntimeError(f"run folder already exists: {out_dir}")
    out_dir.mkdir(parents=True)
    with np.load(strands_npz) as z:
        strands = z[key].astype(np.float32)
    ev = evaluate_strands(case, strands, out_dir, run_id=run_id, fit_views=fit, settings=settings)
    metrics = {"case": case["name"], "run_id": run_id, "fit_views": fit, "fit_views_source": "declared by the caller, not verified", "strands_file": str(strands_npz), "n_strands": int(strands.shape[0]), "n_points": int(strands.shape[1]), **ev}
    _write_run_files(out_dir, {"case": str(case_path), "fit_views": fit, "strands_file": str(strands_npz), "coverage": asdict(settings)}, metrics)
    print(summary_line(case["name"], run_id, ev["summary"]), flush=True)
    return metrics
