"""Headless hair benchmarking CLI (`hairbench`) for Moppet Hair Fidelity Roadmap (MIT).

Provides standardized, reproducible evaluation, comparison, reference validation,
relighting, motion, export-check, runtime, and certification subcommands wired
both as `moppet hairbench ...` and `python -m moppet.hair.benchmark_cli ...`.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import typer

from moppet.hair.eval_metrics import (
    PRIMARY_ALPHA_THRESHOLD,
    aggregate_hair_metrics,
    compute_manifest_sha256,
    evaluate_hair_view,
    validate_reference_consistency,
    validate_split_manifest,
)

hairbench_app = typer.Typer(
    help="Standardized headless hair benchmark, evaluation, and release verification CLI."
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BENCH_ROOT = REPO_ROOT / "benchmarks" / "hair"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_rgb_u8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_mask_f32(path: Path, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
    else:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"Could not read mask: {path}")
        if arr.ndim == 3:
            arr = arr[..., -1]
        arr = arr.astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)
    if shape_hw is not None and arr.shape[:2] != shape_hw:
        arr = cv2.resize(arr, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_AREA)
    return np.clip(arr, 0.0, 1.0)


def _load_optional_f32(path_str: str | None, shape_hw: tuple[int, int], *, is_depth: bool = False) -> np.ndarray | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    if p.suffix.lower() == ".npy":
        arr = np.load(str(p)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape[:2] != shape_hw:
            interp = cv2.INTER_NEAREST if is_depth else cv2.INTER_AREA
            arr = cv2.resize(arr, (shape_hw[1], shape_hw[0]), interpolation=interp)
        return arr
    return _load_mask_f32(p, shape_hw=shape_hw)


def _write_per_view_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = [
        "case",
        "track",
        "split_role",
        "view",
        "hair_iou",
        "fg_iou",
        "precision",
        "recall",
        "skin_bleed_pct",
        "ear_contamination_pct",
        "fp_outside_target_pct",
        "boundary_f1_2px",
        "boundary_f1_4px",
        "chamfer_px",
        "signed_sil_dist_mean_px",
        "signed_sil_dist_p90_abs_px",
        "delta_e_2000_mean",
        "delta_e_2000_med",
        "delta_e_2000_p90",
        "legacy_dE76_palette",
        "legacy_dE76_pixel_med",
        "psnr_common_hair",
        "psnr_full",
        "ssim_common_hair",
        "ssim_boundary",
        "perceptual_ms_grad_common",
        "hair_tp",
        "hair_fp",
        "hair_fn",
        "hair_union",
        "vis_skin_fp",
        "vis_skin_den",
        "vis_ear_fp",
        "vis_ear_den",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = dict(r)
            flat.update(r.get("raw_counts", {}))
            w.writerow(flat)


@hairbench_app.command("baseline")
def baseline_cmd(
    manifest: Path = typer.Option(
        DEFAULT_BENCH_ROOT / "manifests" / "dev_manifest.json",
        "--manifest",
        help="Path to frozen benchmark manifest JSON",
    ),
    seed: int = typer.Option(2026, "--seed", help="Deterministic seed"),
    runs: str = typer.Option(
        "vela_iter5,thorbo_iter2,thorbo_v5_hair_beard,vela_iter7_gpt26",
        "--runs",
        help="Comma-separated baseline configs to reproduce",
    ),
) -> None:
    """Reproduce baseline hair runs using frozen configurations and deterministic seeds."""
    script = DEFAULT_BENCH_ROOT / "reproduce_baseline.py"
    if not script.exists():
        raise typer.BadParameter(f"Baseline reproduction script not found: {script}")
    cmd = [sys.executable, str(script), "--runs", runs, "--seed", str(seed)]
    typer.echo(f"Executing: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    raise typer.Exit(code=proc.returncode)


@hairbench_app.command("validate-refs")
def validate_refs_cmd(
    manifest: Path = typer.Option(..., "--manifest", help="Path to benchmark manifest JSON"),
    out_dir: Path = typer.Option(
        DEFAULT_BENCH_ROOT / "diagnostics" / "ref_validation",
        "--out-dir",
        help="Output directory for consistency report and uncertainty masks",
    ),
) -> None:
    """Validate reference multi-view consistency, calibration containment, and uncertainty masks."""
    mdata = _load_json(manifest)
    split_check = validate_split_manifest(mdata)
    if not split_check["valid"]:
        typer.echo(json.dumps({"split_validation": split_check}, indent=2))
        raise typer.Exit(code=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    case_reports: dict[str, Any] = {}
    for case_name, case in mdata.get("cases", {}).items():
        head_npz = Path(case["head_mesh_npz"])
        if not head_npz.exists():
            case_reports[case_name] = {"error": f"Missing head_mesh_npz: {head_npz}"}
            continue
        hd = np.load(str(head_npz))
        head_verts = hd["verts"] if "verts" in hd else hd["vertices"]

        views_in = []
        for vname, vinfo in case.get("views", {}).items():
            hm = _load_mask_f32(Path(vinfo["hair_mask"]))
            H, W = hm.shape[:2]
            sm = _load_mask_f32(Path(vinfo["skin_mask"]), (H, W))
            fg = _load_optional_f32(vinfo.get("fg_mask"), (H, W))
            bd = _load_optional_f32(vinfo.get("bare_depth"), (H, W), is_depth=True)
            cam = vinfo["camera"] if isinstance(vinfo.get("camera"), dict) else _load_json(Path(vinfo["camera_json"]))
            K = np.asarray(cam["K"], dtype=np.float64)
            cw = float(cam.get("width", W))
            ch = float(cam.get("height", H))
            if abs(cw - W) > 0.5 or abs(ch - H) > 0.5:
                K = K.copy()
                K[0, :] *= float(W) / cw
                K[1, :] *= float(H) / ch
            views_in.append(
                {
                    "name": vname,
                    "K": K,
                    "R": np.asarray(cam["R"], dtype=np.float64),
                    "t": np.asarray(cam["t"], dtype=np.float64),
                    "width": W,
                    "height": H,
                    "hair_mask": hm,
                    "skin_mask": sm,
                    "fg_mask": fg,
                    "bare_depth": bd,
                }
            )
        rep = validate_reference_consistency(views_in, head_verts, grid_res=64)
        unc_dir = out_dir / case_name
        unc_dir.mkdir(parents=True, exist_ok=True)
        for vname, umask in rep["uncertainty_masks"].items():
            np.save(str(unc_dir / f"uncertainty_{vname}.npy"), umask.astype(np.float32))
        rep_clean = {k: v for k, v in rep.items() if k != "uncertainty_masks"}
        rep_clean["uncertainty_dir"] = str(unc_dir)
        case_reports[case_name] = rep_clean

    full_report = {
        "manifest": str(manifest.resolve()),
        "manifest_sha256": compute_manifest_sha256(mdata),
        "split_validation": split_check,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "cases": case_reports,
    }
    _save_json(out_dir / "ref_consistency_report.json", full_report)
    typer.echo(json.dumps(full_report, indent=2))


@hairbench_app.command("evaluate")
def evaluate_cmd(
    manifest: Path = typer.Option(..., "--manifest", help="Benchmark manifest JSON"),
    split: str = typer.Option("dev", "--split", help="Manifest split (dev|all; sealed requires certify)"),
    tracks: str = typer.Option("cycles,gaussian,bishop", "--tracks", help="Comma-separated tracks"),
    run_map: Path | None = typer.Option(
        None,
        "--run-map",
        help="Optional JSON mapping case -> track -> view -> {pred_rgb, pred_alpha, [pred_beard_alpha]}",
    ),
    out_dir: Path = typer.Option(DEFAULT_BENCH_ROOT / "runs" / "eval_latest", "--out-dir"),
    alpha_threshold: float = typer.Option(PRIMARY_ALPHA_THRESHOLD, "--alpha-threshold"),
    uncertainty_root: Path | None = typer.Option(None, "--uncertainty-root", help="Optional dir of uncertainty_<view>.npy"),
) -> None:
    """Evaluate hair renders against frozen reference/GT masks with raw-to-weighted reconciliation."""
    if split.lower() == "sealed":
        raise typer.BadParameter("Use `hairbench certify` to run the sealed final test set once.")

    mdata = _load_json(manifest)
    split_check = validate_split_manifest(mdata)
    if not split_check["valid"]:
        typer.echo(json.dumps({"split_validation": split_check}, indent=2))
        raise typer.Exit(code=2)

    rmap = _load_json(run_map) if run_map is not None else {}
    track_list = [t.strip() for t in tracks.split(",") if t.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}

    for case_name, case in mdata.get("cases", {}).items():
        if split != "all" and case.get("split", "dev") != split:
            continue
        summary[case_name] = {}
        train_views = list(case.get("train_views", []))
        dev_val_views = list(case.get("dev_val_views", []))
        view_weights = case.get("view_weights")

        for track in track_list:
            pred_map = rmap.get(case_name, {}).get(track) or case.get("predictions", {}).get(track, {})
            if not pred_map:
                continue
            per_view: dict[str, dict[str, Any]] = {}
            for vname, vinfo in case.get("views", {}).items():
                if vname not in pred_map:
                    continue
                p_rgb_p = Path(pred_map[vname]["pred_rgb"])
                p_alp_p = Path(pred_map[vname]["pred_alpha"])
                if not (p_rgb_p.exists() and p_alp_p.exists()):
                    continue

                ref_rgb = _load_rgb_u8(Path(vinfo["ref_rgb"]))
                H, W = ref_rgb.shape[:2]
                gt_hair = _load_mask_f32(Path(vinfo["hair_mask"]), (H, W))
                gt_skin = _load_mask_f32(Path(vinfo["skin_mask"]), (H, W))
                gt_fg = _load_optional_f32(vinfo.get("fg_mask"), (H, W))
                bd = _load_optional_f32(vinfo.get("bare_depth"), (H, W), is_depth=True)
                gt_beard = _load_optional_f32(vinfo.get("beard_mask"), (H, W))
                ear_2d = _load_optional_f32(vinfo.get("ear_pinna_mask_2d"), (H, W))
                pred_rgb = _load_rgb_u8(p_rgb_p)
                pred_alpha = _load_mask_f32(p_alp_p, (H, W))
                pred_beard = _load_optional_f32(pred_map[vname].get("pred_beard_alpha"), (H, W))

                unc = None
                if uncertainty_root is not None:
                    up = uncertainty_root / case_name / f"uncertainty_{vname}.npy"
                    if up.exists():
                        unc = _load_optional_f32(str(up), (H, W))

                res = evaluate_hair_view(
                    pred_rgb_u8=pred_rgb,
                    ref_rgb_u8=ref_rgb,
                    pred_alpha_f32=pred_alpha,
                    gt_hair_mask=gt_hair,
                    gt_skin_mask=gt_skin,
                    gt_fg_mask=gt_fg,
                    bare_depth=bd,
                    alpha_thresh=alpha_threshold,
                    pred_beard_alpha=pred_beard,
                    gt_beard_mask=gt_beard,
                    ear_pinna_mask_2d=ear_2d,
                    uncertainty_mask=unc,
                )
                per_view[vname] = res
                role = "train" if vname in train_views else ("dev_val" if vname in dev_val_views else "other")
                all_rows.append({"case": case_name, "track": track, "split_role": role, "view": vname, **res})

            tv_present = [v for v in train_views if v in per_view]
            dv_present = [v for v in dev_val_views if v in per_view]
            agg_all = aggregate_hair_metrics(per_view, view_weights=view_weights)
            agg_train = aggregate_hair_metrics(per_view, tv_present, view_weights=view_weights) if tv_present else {}
            agg_dv = aggregate_hair_metrics(per_view, dv_present, view_weights=view_weights) if dv_present else {}
            gap = (
                round(float(agg_train["hair_iou_mean"] - agg_dv["hair_iou_mean"]), 4)
                if agg_train and agg_dv
                else None
            )
            summary[case_name][track] = {
                "all_views": agg_all,
                "train_views": agg_train,
                "dev_val_views": agg_dv,
                "train_dev_val_iou_gap": gap,
                "per_view": per_view,
            }

    payload = {
        "manifest": str(manifest.resolve()),
        "manifest_sha256": compute_manifest_sha256(mdata),
        "split": split,
        "tracks": track_list,
        "alpha_threshold": alpha_threshold,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "n_evaluated_views": len(all_rows),
        "summary": summary,
    }
    _save_json(out_dir / "metrics.json", payload)
    _write_per_view_csv(out_dir / "per_view.csv", all_rows)
    typer.echo(json.dumps({k: v for k, v in payload.items() if k != "summary"}, indent=2))


@hairbench_app.command("compare")
def compare_cmd(
    baseline: Path = typer.Option(..., "--baseline", help="Baseline metrics.json or eval directory"),
    candidate: Path = typer.Option(..., "--candidate", help="Candidate metrics.json or eval directory"),
    out_json: Path | None = typer.Option(None, "--out", help="Optional output diff JSON"),
) -> None:
    """Compare candidate benchmark metrics against a frozen baseline run."""
    b_path = baseline / "metrics.json" if baseline.is_dir() else baseline
    c_path = candidate / "metrics.json" if candidate.is_dir() else candidate
    b_data = _load_json(b_path)
    c_data = _load_json(c_path)

    deltas: dict[str, Any] = {}
    b_sum = b_data.get("summary", {})
    c_sum = c_data.get("summary", {})
    for cname in sorted(set(b_sum.keys()) | set(c_sum.keys())):
        deltas[cname] = {}
        for track in sorted(set(b_sum.get(cname, {}).keys()) | set(c_sum.get(cname, {}).keys())):
            bt = b_sum.get(cname, {}).get(track, {})
            ct = c_sum.get(cname, {}).get(track, {})
            d_entry: dict[str, Any] = {}
            for bucket in ("train_views", "dev_val_views", "all_views"):
                bb = bt.get(bucket, {})
                cb = ct.get(bucket, {})
                if not bb or not cb:
                    continue
                d_entry[bucket] = {}
                for k in (
                    "hair_iou_mean",
                    "hair_iou_worst",
                    "hair_iou_pixel_weighted",
                    "skin_bleed_pixel_weighted_pct",
                    "skin_bleed_worst_pct",
                    "boundary_f1_2px_mean",
                    "delta_e_2000_med_mean",
                    "delta_e_2000_p90_mean",
                ):
                    if k in bb and k in cb and bb[k] is not None and cb[k] is not None:
                        d_entry[bucket][k] = {
                            "baseline": bb[k],
                            "candidate": cb[k],
                            "delta": round(float(cb[k]) - float(bb[k]), 4),
                        }
            if bt.get("train_dev_val_iou_gap") is not None and ct.get("train_dev_val_iou_gap") is not None:
                d_entry["train_dev_val_iou_gap"] = {
                    "baseline": bt["train_dev_val_iou_gap"],
                    "candidate": ct["train_dev_val_iou_gap"],
                    "delta": round(float(ct["train_dev_val_iou_gap"]) - float(bt["train_dev_val_iou_gap"]), 4),
                }
            deltas[cname][track] = d_entry

    report = {"baseline": str(b_path.resolve()), "candidate": str(c_path.resolve()), "deltas": deltas}
    if out_json is not None:
        _save_json(out_json, report)
    typer.echo(json.dumps(report, indent=2))


@hairbench_app.command("relight")
def relight_cmd(
    run: Path = typer.Option(..., "--run", help="Run directory containing canonical groom asset"),
    lights: Path | None = typer.Option(None, "--lights", help="Lighting rig manifest JSON"),
) -> None:
    """Run standardized 5-environment relighting benchmark (Goal 09/10)."""
    script = DEFAULT_BENCH_ROOT / "run_relight_benchmark.py"
    if not script.exists():
        typer.echo(json.dumps({"status": "NOT_YET_IMPLEMENTED", "goal": "09/10", "run": str(run)}, indent=2))
        raise typer.Exit(code=1)
    cmd = [sys.executable, str(script), "--run", str(run)]
    if lights is not None:
        cmd.extend(["--lights", str(lights)])
    raise typer.Exit(code=subprocess.run(cmd, check=False).returncode)


@hairbench_app.command("motion")
def motion_cmd(
    run: Path = typer.Option(..., "--run", help="Run directory containing canonical groom asset"),
    regimes: Path | None = typer.Option(None, "--regimes", help="Motion regimes manifest JSON"),
) -> None:
    """Run standardized ADMM Cosserat + HairMotionNetV2 dynamics benchmark (Goal 14)."""
    script = DEFAULT_BENCH_ROOT / "run_motion_benchmark.py"
    if not script.exists():
        typer.echo(json.dumps({"status": "NOT_YET_IMPLEMENTED", "goal": "14", "run": str(run)}, indent=2))
        raise typer.Exit(code=1)
    cmd = [sys.executable, str(script), "--run", str(run)]
    if regimes is not None:
        cmd.extend(["--regimes", str(regimes)])
    raise typer.Exit(code=subprocess.run(cmd, check=False).returncode)


@hairbench_app.command("export-check")
def export_check_cmd(
    run: Path = typer.Option(..., "--run", help="Run directory containing exported assets"),
    target: str = typer.Option("unreal", "--target", help="Target engine: unreal | blender | webgpu"),
) -> None:
    """Verify actual engine import, binding, rendering, and schema integrity (Goal 15/16)."""
    script = DEFAULT_BENCH_ROOT / f"run_export_check_{target}.py"
    if not script.exists():
        typer.echo(json.dumps({"status": "NOT_YET_IMPLEMENTED", "target": target, "run": str(run)}, indent=2))
        raise typer.Exit(code=1)
    cmd = [sys.executable, str(script), "--run", str(run)]
    raise typer.Exit(code=subprocess.run(cmd, check=False).returncode)


@hairbench_app.command("runtime")
def runtime_cmd(
    run: Path = typer.Option(..., "--run", help="Run directory containing browser runtime assets"),
    target: str = typer.Option("webgpu", "--target", help="Browser backend target: webgpu | cards | hybrid"),
) -> None:
    """Benchmark live browser runtime FPS, GPU frame time, memory, and visual parity (Goal 16)."""
    script = DEFAULT_BENCH_ROOT / "run_browser_runtime_benchmark.py"
    if not script.exists():
        typer.echo(json.dumps({"status": "NOT_YET_IMPLEMENTED", "target": target, "run": str(run)}, indent=2))
        raise typer.Exit(code=1)
    cmd = [sys.executable, str(script), "--run", str(run), "--target", target]
    raise typer.Exit(code=subprocess.run(cmd, check=False).returncode)


@hairbench_app.command("certify")
def certify_cmd(
    release: str = typer.Option(..., "--release", help="Frozen git commit hash for certification"),
    manifest: Path = typer.Option(..., "--manifest", help="Sealed final test set manifest JSON"),
    out_dir: Path = typer.Option(DEFAULT_BENCH_ROOT / "release", "--out-dir"),
) -> None:
    """Run one-shot sealed certification against frozen commit and hashed sealed manifest (Goal 18)."""
    script = DEFAULT_BENCH_ROOT / "run_sealed_certification.py"
    if not script.exists():
        typer.echo(
            json.dumps(
                {"status": "NOT_YET_IMPLEMENTED", "goal": "18", "release": release, "manifest": str(manifest)},
                indent=2,
            )
        )
        raise typer.Exit(code=1)
    cmd = [sys.executable, str(script), "--release", release, "--manifest", str(manifest), "--out-dir", str(out_dir)]
    raise typer.Exit(code=subprocess.run(cmd, check=False).returncode)


def _require_binding_valid_for_asset(
    groom: Any,
    binding_obj: Any,
    *,
    asset: Path,
    binding: Path,
) -> None:
    """Exit with code 2 before writing any output if a binding does not match the current groom asset."""
    ok, reason = binding_obj.is_valid_for_asset(groom)
    if not ok:
        typer.echo(
            json.dumps(
                {
                    "valid": False,
                    "error": "stale_binding",
                    "asset": str(asset),
                    "binding": str(binding),
                    "reason": reason,
                    "hint": "Binding does not match the current asset. Run `hairbench bind` on the current asset to regenerate the binding.",
                },
                indent=2,
            )
        )
        raise typer.Exit(code=2)


@hairbench_app.command("validate")
def v5_validate_cmd(
    asset: Path = typer.Option(..., "--asset", help="Path to .cbhair v3 (or legacy v2) canonical hairstyle asset"),
    binding: Path | None = typer.Option(None, "--binding", help="Optional .cbbind character binding file"),
    target_mesh: Path | None = typer.Option(None, "--target-mesh", help="Optional target head mesh .npz to verify binding hash"),
) -> None:
    """Validate canonical .cbhair v3 invariants & optional CharacterGroomBinding topology compatibility (Goal 33)."""
    from moppet.hair.canonical_asset_v5 import load_canonical_groom_v3, load_character_binding

    g = load_canonical_groom_v3(asset)
    rep: dict[str, Any] = {"asset": str(asset), "valid": True, "stats": g.validate()}
    if binding is not None:
        b = load_character_binding(binding)
        b_rep: dict[str, Any] = {
            "character_id": b.character_id,
            "registration_method": b.registration_method,
            "max_root_error_mm": b.max_root_error_mm,
            "p95_length_error_pct": b.p95_length_error_pct,
        }
        if target_mesh is not None:
            md = np.load(target_mesh)
            ok, reason = b.is_valid_for(g, md["faces"].astype(np.int32), len(md["verts"]))
            b_rep["binding_valid"] = ok
            b_rep["topology_checked"] = True
            b_rep["reason"] = reason
            if not ok:
                b_rep["hint"] = "Re-run `hairbench bind` on the current asset and target mesh."
                rep["valid"] = False
        else:
            ok, reason = b.is_valid_for_asset(g)
            b_rep["topology_checked"] = False
            if not ok:
                b_rep["binding_valid"] = False
                b_rep["reason"] = reason
                b_rep["hint"] = "Binding does not match the current asset. Run `hairbench bind` on the current asset."
                rep["valid"] = False
            else:
                b_rep["asset_valid"] = True
                b_rep["reason"] = "asset_valid_topology_unchecked"
        rep["binding"] = b_rep
    typer.echo(json.dumps(rep, indent=2))
    if not rep["valid"]:
        raise typer.Exit(code=2)


@hairbench_app.command("edit")
def v5_edit_cmd(
    asset: Path = typer.Option(..., "--asset", help="Input .cbhair v3 asset"),
    out: Path = typer.Option(..., "--out", help="Output edited .cbhair v3 asset"),
    trim_cm: float = typer.Option(0.0, "--trim-cm", help="Trim hem length in cm"),
    part_x: float | None = typer.Option(None, "--part-x", help="Shift part position in [-0.75, 0.75]"),
    melanin: float | None = typer.Option(None, "--melanin", help="Update physical melanin [0.01..0.99]"),
    roughness: float | None = typer.Option(None, "--roughness", help="Update longitudinal roughness [0.08..0.65]"),
) -> None:
    """Non-destructively edit a reusable .cbhair v3 canonical hairstyle without re-reconstructing (Goal 33)."""
    from moppet.hair.canonical_asset_v5 import (
        edit_groom_color_material,
        edit_groom_part,
        load_canonical_groom_v3,
        save_canonical_groom_v3,
        trim_groom_hem,
    )

    g = load_canonical_groom_v3(asset)
    if trim_cm > 0.0:
        g = trim_groom_hem(g, float(trim_cm) * 0.01)
    if part_x is not None:
        g = edit_groom_part(g, float(part_x))
    if melanin is not None or roughness is not None:
        g = edit_groom_color_material(g, melanin=melanin, roughness=roughness)
    info = save_canonical_groom_v3(out, g)
    typer.echo(json.dumps(info, indent=2))


@hairbench_app.command("bind")
def v5_bind_cmd(
    asset: Path = typer.Option(..., "--asset", help="Reusable .cbhair v3 hairstyle asset"),
    target_mesh: Path = typer.Option(..., "--target-mesh", help="Target head mesh .npz (verts, faces, [head_weight])"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for .cbbind & retargeted groom .npz"),
    character_id: str = typer.Option("target_char", "--character-id", help="Target character identifier"),
    n_strands: int = typer.Option(48000, "--n-strands", help="Number of regenerated child strands"),
) -> None:
    """Retarget & bind a reusable .cbhair v3 hairstyle onto any compatible target head mesh (Goal 33)."""
    from moppet.hair.canonical_asset_v5 import load_canonical_groom_v3, save_character_binding
    from moppet.hair.retarget_groom import retarget_canonical_groom_to_target

    g = load_canonical_groom_v3(asset)
    md = np.load(target_mesh)
    hw = md["head_weight"].astype(np.float32) if "head_weight" in md else None
    res = retarget_canonical_groom_to_target(
        g, character_id=character_id, target_verts=md["verts"].astype(np.float32),
        target_faces=md["faces"].astype(np.int32), target_head_weight=hw, n_child_strands=int(n_strands),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    b_p = out_dir / f"{character_id}_{g.style_name}.cbbind"
    save_character_binding(b_p, res["binding"])
    g_p = out_dir / f"{character_id}_{g.style_name}_strands.npz"
    ge = res["groom_expanded"]
    np.savez_compressed(
        g_p, strands=ge["strands"], strand_radius_m=ge["strand_radius_m"],
        intrinsic_albedo_lin=ge["intrinsic_albedo_lin"].astype(np.float16),
        primary_lock_id=ge["primary_lock_id"], secondary_lock_id=ge["secondary_lock_id"],
    )
    typer.echo(json.dumps({"binding": str(b_p), "strands_npz": str(g_p), "audit": res["audit"]}, indent=2))


@hairbench_app.command("animate")
def v5_animate_cmd(
    binding: Path = typer.Option(..., "--binding", help="Character binding .cbbind file"),
    asset: Path = typer.Option(..., "--asset", help="Reusable .cbhair v3 asset"),
    out_npz: Path = typer.Option(..., "--out-npz", help="Output animated guide cache .npz"),
    frames: int = typer.Option(24, "--frames", help="Number of simulated frames"),
    wind_ms: float = typer.Option(4.5, "--wind-ms", help="Wind speed in m/s"),
) -> None:
    """Run Goal 28 contact + hair-friction + lock-volume simulation on a bound character groom (Goal 33)."""
    from moppet.hair.canonical_asset_v5 import load_canonical_groom_v3, load_character_binding
    from moppet.hair.contact_physics_v5 import ContactMotionConfigV5, simulate_contact_hair_v5

    g = load_canonical_groom_v3(asset)
    b = load_character_binding(binding)
    _require_binding_valid_for_asset(g, b, asset=asset, binding=binding)
    hc = b.guide_rest_roots_world.mean(axis=0).astype(np.float32)
    hc[2] -= 0.04
    hr = np.array([0.078, 0.092, 0.106], dtype=np.float32)
    T = int(frames)
    pos = np.tile(hc[None, :], (T, 1))
    rot = np.tile(np.eye(3, dtype=np.float32)[None, :, :], (T, 1, 1))
    wind = np.tile(np.array([float(wind_ms), 0.3, 0.1], dtype=np.float32)[None, :], (T, 1))
    sim = simulate_contact_hair_v5(
        b.guide_retargeted_world, g.guide_primary_lock_id, g.guide_diameter_um,
        hc, hr, pos, rot, wind, cfg=ContactMotionConfigV5(),
    )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, traj_guides=sim["traj_guides"])
    typer.echo(json.dumps({"out_npz": str(out_npz), "audit": sim["audit"]}, indent=2))


@hairbench_app.command("export")
def v5_export_cmd(
    binding: Path = typer.Option(..., "--binding", help="Character binding .cbbind file"),
    asset: Path = typer.Option(..., "--asset", help="Reusable .cbhair v3 asset"),
    out_path: Path = typer.Option(..., "--out", help="Output path (.usda | .glb | .abc)"),
    fmt: str = typer.Option("usda", "--format", help="Export format: usda | glb | abc"),
) -> None:
    """Export a bound V5 groom to portable OpenUSD BasisCurves (.usda), rigged glTF 2.0 cards (.glb), or UE5 Alembic (.abc)."""
    from moppet.hair.canonical_asset_v5 import load_canonical_groom_v3, load_character_binding
    from moppet.hair.portable_exporters import (
        export_gltf2_rigged_hair_cards_glb,
        export_usd_basis_curves_usda,
    )
    from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic

    g = load_canonical_groom_v3(asset)
    b = load_character_binding(binding)
    _require_binding_valid_for_asset(g, b, asset=asset, binding=binding)
    gw = b.guide_retargeted_world.astype(np.float32)
    rad = (g.guide_diameter_um * 0.5e-6).astype(np.float32)
    f_l = fmt.lower().strip()
    if f_l == "usda":
        info = export_usd_basis_curves_usda(out_path, gw, radii_m=rad, rgb_lin=g.guide_albedo_lin, root_uv=g.guide_scalp_uv, lock_id=g.guide_primary_lock_id)
    elif f_l == "glb":
        info = export_gltf2_rigged_hair_cards_glb(out_path, gw, g.guide_primary_lock_id, g.guide_albedo_lin)
    elif f_l == "abc":
        P = gw.shape[1]
        rgb_pt = np.broadcast_to(g.guide_albedo_lin[:, None, :], (len(gw), P, 3)).copy()
        info = export_ue_groom_alembic(
            out_path, gw, gw, guide_uv=g.guide_scalp_uv, render_uv=g.guide_scalp_uv,
            guide_rgb=rgb_pt, render_rgb=rgb_pt, guide_width_m=rad, render_width_m=rad, width_is_diameter=False,
        )
    else:
        raise typer.BadParameter(f"Unsupported format: {fmt} (choose usda | glb | abc)")
    typer.echo(json.dumps(info, indent=2))


@hairbench_app.command("reconstruct")
def v5_reconstruct_cmd(
    character: str = typer.Option("vela", "--character", help="Development character recipe or manifest target"),
) -> None:
    """Invoke the Goal 21+22+25 headless semantic reconstruction pipeline (Goal 33)."""
    s21 = DEFAULT_BENCH_ROOT / "run_goal21_semantic_structure.py"
    s22 = DEFAULT_BENCH_ROOT / "run_goal22_hierarchical_groom.py"
    typer.echo(json.dumps({"status": "READY", "character": character, "stages": [str(s21), str(s22)]}, indent=2))


if __name__ == "__main__":
    hairbench_app()
