"""``python -m moppet.hairbench <command>`` — headless hair benchmark commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from moppet.core.paths import package_root
from moppet.hairbench.cases import load_case


def _cmd_freeze(args: argparse.Namespace) -> int:
    from moppet.hairbench.freeze import run_freeze

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    man = run_freeze(spec, package_root())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")
    m = man["mirror"]
    total = sum(e["bytes"] for e in m["files"])
    print(f"mirrored {len(m['files'])} files, {total / 1e6:.1f} MB -> {out}")
    print(f"skipped large referenced dirs: {len(m['skipped_large_dirs'])}")
    for s in m["skipped_large_dirs"]:
        print(f"   {s['src']}   (referenced by {Path(s['referenced_by']).name})")
    print(f"missing referenced paths: {len(m['missing'])}")
    for p in m["missing"]:
        print(f"   {p}")
    print(f"mirrored text files that still name paths outside this checkout: {len(man['unmapped_absolute_paths'])}")
    for f, paths in man["unmapped_absolute_paths"].items():
        for p in paths:
            print(f"   {Path(f).name}: {p}")
    print(f"outside paths the specification allows by name: {man['allowed_outside_paths_found']}")
    print(f"scripts with relative climbs, home or environment lookups (read them): {len(man['dynamic_path_constructs'])}")
    print(f"verification problems: {len(man['problems'])}")
    from moppet.hairbench.freeze import freeze_failures

    failures = freeze_failures(man)
    for f in failures:
        print(f"FAIL {f}")
    return 1 if failures else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from moppet.hairbench.mirror import verify_mirror

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    from moppet.hairbench.freeze import scan_mirrored_text

    problems = verify_mirror(man["mirror"], check_sources=args.sources)
    for p in problems:
        print(f"{p['kind']}: {p['path']}")
    print(f"{len(man['mirror']['files'])} files checked, {len(problems)} problems")
    scan = scan_mirrored_text(man["mirror"], man["worktree_root"], man["spec"].get("allowed_outside_paths", ()))
    for f, paths in scan["unmapped_absolute_paths"].items():
        for q in paths:
            print(f"outside path: {Path(f).name}: {q}")
    for f, lines in scan["dynamic_path_constructs"].items():
        for n, line in lines:
            print(f"read this line: {Path(f).name}:{n}: {line[:140]}")
    print(f"paths leading outside the mirror: {sum(len(v) for v in scan['unmapped_absolute_paths'].values())}; allowed by name: {scan['allowed_outside_paths_found']}")
    return 1 if problems or scan["unmapped_absolute_paths"] else 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from moppet.hairbench.replay import code_state, require_clean_code, run_replay

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    require_clean_code(code_state(package_root()), allow_dirty=args.allow_dirty)
    status = run_replay(man, args.run, args.run_id, timeout_s=args.timeout)
    print(json.dumps({k: status[k] for k in ("run_name", "run_id", "returncode", "elapsed_s", "timed_out", "gpu_peak")}))
    return 0 if status["returncode"] == 0 else 1


def _cmd_case_from_step0(args: argparse.Namespace) -> int:
    from moppet.hairbench.cases import case_from_step0, validate_case

    case = case_from_step0(args.step0, name=args.name, character=args.character, fit_views=args.fit, dev_validation_views=args.dev)
    problems = validate_case(case)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(case, indent=1), encoding="utf-8")
    print(f"{args.name}: {len(case['views'])} views -> {out}; problems: {problems}")
    return 1 if problems else 0


def _cmd_evaluate_renders(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from moppet.hairbench.cases import load_view_reference
    from moppet.hairbench.evaluate import evaluate_view, summarize_views

    case = load_case(args.case)
    rdir = Path(args.renders_dir)
    results = {}
    for vn, v in case["views"].items():
        rgb_p = rdir / f"{args.prefix}{vn}.png"
        npy_p = rdir / f"{args.prefix}alpha_{vn}.npy"
        mask_p = rdir / f"{args.prefix}mask_{vn}.png"
        if not rgb_p.exists():
            print(f"skip {vn}: no {rgb_p.name}")
            continue
        w, h = v["width"], v["height"]
        rgb = cv2.cvtColor(cv2.imread(str(rgb_p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        alpha = np.load(npy_p).astype(np.float32) if npy_p.exists() else cv2.imread(str(mask_p), 0).astype(np.float32) / 255.0
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        results[vn] = evaluate_view(rgb, alpha, load_view_reference(case, vn), pred_threshold=args.pred_threshold)
    fit = [n for n, v in case["views"].items() if v["split"] == "fit"]
    dev = [n for n, v in case["views"].items() if v["split"] == "dev_validation"]
    doc = {"case": case["name"], "label": args.label, "renders_dir": str(rdir), "prefix": args.prefix,
           "pred_threshold": args.pred_threshold, "per_view": results, "summary": summarize_views(results, fit_views=fit, dev_validation_views=dev)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    s = doc["summary"]
    for split in ("fit", "dev_validation"):
        b = s[split]
        if not b["views"]:
            continue
        print(f"[{case['name']} {args.label} {split:14s} n={len(b['views'])}] IoU {b['hair_iou']['mean_of_views']:.3f} (worst {b['hair_iou']['worst']:.3f} {b['hair_iou']['worst_view']})"
              f" | skin false hair pooled {100*b['skin_false_hair']['pooled']:.2f}% worst {100*b['skin_false_hair']['worst']:.2f}%"
              f" | outside target {100*b['hair_outside_target']['pooled']:.1f}% | boundary F@2px {b['boundary.f_score']['mean_of_views']:.3f}"
              f" | |sil| median {b['silhouette.median_abs_mm']['mean_of_views']:.1f} mm p95 {b['silhouette.p95_abs_mm']['mean_of_views']:.1f} mm"
              f" | dE00 median {b['color.median_de00']['mean_of_views']:.1f} p90 {b['color.p90_de00']['mean_of_views']:.1f}")
    print(f"gap (fit - dev_validation hair IoU): {s['gap']['hair_iou_fit_minus_dev_validation']:.3f}")
    return 0


def _cmd_reference_consistency(args: argparse.Namespace) -> int:
    from moppet.hairbench.camera import Camera
    from moppet.hairbench.cases import load_view_reference
    from moppet.hairbench.consistency import calibration_agreement, leave_one_out_hull_violation

    case = load_case(args.case)
    refs = {vn: load_view_reference(case, vn) for vn in case["views"]}
    cams = {vn: Camera.from_view(v) for vn, v in case["views"].items()}
    hull = leave_one_out_hull_violation(
        cams, {vn: r.ref_foreground for vn, r in refs.items()}, {vn: r.ref_hair for vn, r in refs.items()},
        center=case["head_center"], half_extent=tuple(args.half_extent), grid_res=args.grid_res, return_masks=True,
    )
    doc = {"case": case["name"], "grid_res": args.grid_res, "half_extent_m": list(args.half_extent), "views": {}}
    if args.write_confidence:
        import cv2
        import numpy as np

        from moppet.core.paths import package_root as _root

        conf_dir = Path(args.case).with_suffix("") .parent / f"{case['name']}_confidence"
        conf_dir.mkdir(parents=True, exist_ok=True)
        for vn in refs:
            cv2.imwrite(str(conf_dir / f"{vn}.png"), np.where(hull[vn]["unexplained_mask"], 0, 255).astype(np.uint8))
            case["views"][vn]["confidence_mask"] = str((conf_dir / f"{vn}.png").resolve().relative_to(_root())).replace("\\", "/")
            case["views"][vn]["hair_unexplained_by_other_views"] = round(hull[vn]["unexplained"]["value"], 5)
        Path(args.case).write_text(json.dumps(case, indent=1), encoding="utf-8")
    for h in hull.values():
        h.pop("unexplained_mask", None)
    print(f"{'view':28s} {'split':15s} {'hair unexplained':>17s} {'blame':>7s} {'skin outside head':>18s} {'head outside ref':>17s}")
    for vn, r in refs.items():
        agree = calibration_agreement(visible_skin=r.visible_skin, bare_foreground=r.bare_foreground, ref_foreground=r.ref_foreground)
        doc["views"][vn] = {"split": case["views"][vn]["split"], **hull[vn], **agree}
        print(f"{vn:28s} {case['views'][vn]['split']:15s} {100*hull[vn]['unexplained']['value']:16.2f}% {hull[vn]['blame']:7.3f}"
              f" {100*agree['skin_outside_head']['value']:17.2f}% {100*agree['head_outside_reference']['value']:16.2f}%")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


def _parse_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key] = value
    return out


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    from moppet.hairbench.runs import reconstruct_and_evaluate

    if args.require_clean:
        from moppet.hairbench.envinfo import code_state, require_clean_code

        try:
            require_clean_code(code_state(package_root()))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
    m = reconstruct_and_evaluate(args.case, args.run_id, fit_views=args.fit_views, overrides=_parse_overrides(args.set))
    if m["groom_problems"]:
        print("groom problems:", m["groom_problems"])
    return 0


def _cmd_evaluate_strands(args: argparse.Namespace) -> int:
    from moppet.hairbench.runs import evaluate_strands_file

    evaluate_strands_file(args.case, args.strands, args.run_id, fit_views=args.fit_views, key=args.key)
    return 0


def _cmd_rerender_stored(args: argparse.Namespace) -> int:
    from moppet.hairbench.freeze import STORED_BASELINE_REL
    from moppet.hairbench.legacy_render import rerender_stored_gaussian_tracks
    from moppet.hairbench.runs import run_dir_for

    params = json.loads(Path(args.params).read_text(encoding="utf-8"))["runs"][args.run]
    out_dir = run_dir_for(args.run_id, args.run)
    if args.cycles:
        from moppet.hairbench.legacy_render import rerender_stored_cycles

        c = rerender_stored_cycles(args.run, params, package_root() / STORED_BASELINE_REL / args.run, out_dir)
        deltas = "  ".join(f"{k} {v:.4f}" for k, v in c["worst_abs_delta"].items())
        print(f"[{args.run} cycles {c['backend']}] worst mean |8-bit diff| vs stored image {c['worst_mean_abs_level_diff']:.3f} levels | worst mask IoU new-vs-stored {c['worst_mask_iou_new_vs_stored']:.4f} | worst |delta| vs stored report: {deltas}")
        return 0
    if out_dir.exists():
        raise SystemExit(f"run folder already exists: {out_dir}")
    res = rerender_stored_gaussian_tracks(args.run, params, package_root() / STORED_BASELINE_REL / args.run, out_dir)
    for track in ("cylindrical", "bishop"):
        t = res[track]
        deltas = "  ".join(f"{k} {v:.4f}" for k, v in t["worst_abs_delta"].items())
        print(f"[{args.run} {track}] worst mean |8-bit diff| vs stored image {t['worst_mean_abs_level_diff']:.3f} levels | worst |delta| vs stored report: {deltas}")
    return 0


def _cmd_baseline_table(args: argparse.Namespace) -> int:
    import csv

    from moppet.hairbench.baseline_collect import collect_baseline_rows, reproduction_summary
    from moppet.hairbench.baseline_table import aggregate_by_split
    from moppet.hairbench.envinfo import collect_environment
    from moppet.hairbench.freeze import STORED_BASELINE_REL
    from moppet.hairbench.mirror import sha256_file
    from moppet.hairbench.replay import RUNS_REL

    root = package_root()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    for run, rs in spec["runs"].items():
        reports = sorted((root / STORED_BASELINE_REL / run).glob("*report*.json"))
        rs["report"] = reports[0].name if reports else "missing"
    rows = collect_baseline_rows(spec, stored_root=root / STORED_BASELINE_REL, rerender_root=root / RUNS_REL / args.rerender_run_id)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "source", "track", "view", "split", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    summary = reproduction_summary(rows)
    agg = aggregate_by_split(rows)
    manifest = {
        "environment": collect_environment(),
        "freeze_manifest": {"path": args.freeze, "sha256": sha256_file(args.freeze)},
        "spec": {"path": args.spec, "sha256": sha256_file(args.spec)},
        "stored_reports": {run: {"file": rs["report"], "sha256": sha256_file(root / STORED_BASELINE_REL / run / rs["report"])} for run, rs in spec["runs"].items() if rs["report"] != "missing"},
        "rerender_run_id": args.rerender_run_id,
        "reproduction_summary": summary,
        "split_means": [a for a in agg if a["metric"] in ("hair_iou", "skin_bleed_pct", "hair_dE_palette", "hair_dE_pixel_med", "psnr_hair")],
        "rows_in_metrics_csv": len(rows),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for srow in summary:
        d = "  ".join(f"{k} {v:.4f}" for k, v in srow["worst_abs_delta"].items() if k in ("hair_iou", "skin_bleed_pct", "hair_dE_palette", "psnr_hair"))
        print(f"{srow['run']:22s} {srow['track']:9s} {srow['status']:16s} n={srow['n_values_compared']:3d}  worst |delta|: {d}")
    return 0


def _cmd_protocol(args: argparse.Namespace) -> int:
    from moppet.hairbench.protocol import camera_yaw_deg, protocol_subsets
    from moppet.hairbench.runs import reconstruct_and_evaluate, run_dir_for

    case = load_case(args.case)
    subsets = protocol_subsets(case)
    if args.only:
        subsets = {k: v for k, v in subsets.items() if k in set(args.only)}
    for name, views in subsets.items():
        yaws = ", ".join(f"{camera_yaw_deg(case['views'][v], case['head_center']):.0f}" for v in views)
        run_id = f"{args.run_id_prefix}-{name}"
        if args.list:
            print(f"{run_id}: {views} (camera yaw {yaws} deg)")
            continue
        if run_dir_for(run_id, case["name"]).exists():
            print(f"skip {run_id}: already run")
            continue
        reconstruct_and_evaluate(args.case, run_id, fit_views=views, overrides=_parse_overrides(args.set))
    return 0


def _cmd_case_labels(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from moppet.hair.canonical_scalp import extract_topological_ear_pinna
    from moppet.hairbench.camera import Camera
    from moppet.hairbench.cases import load_bare_depth
    from moppet.hairbench.labels import vertex_set_mask_in_view

    root = package_root()
    case = load_case(args.case)
    head = np.load(root / case["head_mesh"])
    # The ear is a label of the base mesh topology: the bundled scalp template carries it for every head
    # built on that topology. Geometric detection is only the fallback for other topologies.
    template = root / "assets" / "scalp" / "canonical_scalp_female_v2.npz"
    ear_verts = np.load(template)["ear_pinna_mask"].astype(bool) if template.exists() else np.zeros(0, bool)
    source = "base-topology label (assets/scalp/canonical_scalp_female_v2.npz)"
    if len(ear_verts) != len(head["verts"]):
        ear_verts, _info = extract_topological_ear_pinna(head["verts"].astype(np.float32), head["faces"].astype(np.int32), head["head_weight"].astype(np.float32))
        source = "geometric detection (extract_topological_ear_pinna)"
    case["ear_label_source"] = source
    out_dir = Path(args.case).parent / f"{case['name']}_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{case['name']}: {int(ear_verts.sum())} ear vertices from the head mesh")
    for vn, v in case["views"].items():
        m = vertex_set_mask_in_view(head["verts"], head["faces"], ear_verts, Camera.from_view(v), load_bare_depth(case, vn))
        cv2.imwrite(str(out_dir / f"ear_{vn}.png"), (m * 255).astype(np.uint8))
        v["ear_mask"] = str((out_dir / f"ear_{vn}.png").resolve().relative_to(root)).replace("\\", "/")
        print(f"   {vn}: ear region {int(m.sum())} px")
    case["ear_vertex_count"] = int(ear_verts.sum())
    Path(args.case).write_text(json.dumps(case, indent=1), encoding="utf-8")
    return 0


def _cmd_protocol_summary(args: argparse.Namespace) -> int:
    from moppet.hairbench.protocol import leave_one_out_scores, protocol_subsets, protocol_table, unseen_sentence
    from moppet.hairbench.runs import run_dir_for

    case = load_case(args.case)
    runs, missing = {}, []
    for name in protocol_subsets(case):
        mp = run_dir_for(f"{args.run_id_prefix}-{name}", case["name"]) / "metrics.json"
        if mp.exists():
            runs[name] = json.loads(mp.read_text(encoding="utf-8"))
        else:
            missing.append(name)
    views = list(case["views"])
    short = {v: v.split("-", 2)[-1][:12] for v in views}
    lines = [f"### {case['name']} — `{args.run_id_prefix}-*`", ""]
    for metric, title, scale in (("hair_iou", "Hair IoU", 1.0), ("skin_false_hair", "False hair on visible skin (%)", 100.0), ("hair_outside_target", "Predicted hair outside the reference hair (%)", 100.0)):
        lines += [f"**{title}** — a value in *italics* is a view the fit did not see.", "", "| Subset | " + " | ".join(short[v] for v in views) + " | seen mean | unseen mean | unseen worst |", "|---|" + "---|" * (len(views) + 3)]
        fmt = (lambda x: f"{x * scale:.3f}") if scale == 1.0 else (lambda x: f"{x * scale:.1f}")
        for r in protocol_table(runs, metric=metric):
            cells = []
            for v in views:
                x, seen = r["views"][v]
                cells.append(fmt(x) if seen else f"*{fmt(x)}*")
            worst = f"{fmt(r['unseen_worst'])} ({short[r['unseen_worst_view']]})" if r["unseen_worst_view"] else "—"
            unseen = fmt(r["unseen_mean"]) if r["n_unseen"] else "—"
            lines.append(f"| {r['subset']} | " + " | ".join(cells) + f" | {fmt(r['seen_mean'])} | {unseen} | {worst} |")
        lines.append("")
    lines += [unseen_sentence(runs), ""]
    loo = leave_one_out_scores(runs, metric="hair_iou")
    if loo:
        lines += ["**Leave-one-view-out hair IoU**", "", "| View | seen by the full fit | left out | drop |", "|---|---|---|---|"]
        for v, d in loo.items():
            lines.append(f"| {short.get(v, v)} | {d['seen_in_full']:.3f} | {d['left_out']:.3f} | {d['seen_in_full'] - d['left_out']:.3f} |")
        vals = [d["left_out"] for d in loo.values()]
        lines += ["", f"Mean left-out IoU {sum(vals) / len(vals):.3f}, worst {min(vals):.3f}.", ""]
    if missing:
        lines += [f"Not run: {', '.join(missing)}.", ""]
    text = "\n".join(lines)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _cmd_parity_ablation(args: argparse.Namespace) -> int:
    import numpy as np

    from moppet.hairbench.freeze import STORED_BASELINE_REL
    from moppet.hairbench.parity import parity_ablation
    from moppet.hairbench.runs import run_dir_for

    root = package_root()
    params = json.loads(Path(args.params).read_text(encoding="utf-8"))["runs"][args.run]
    stored = root / STORED_BASELINE_REL / args.run
    case = json.loads((root / params["case"]).read_text(encoding="utf-8"))
    cyc_cfg = json.loads((stored / "02_track1_cycles" / "_track1_cycles_in.json").read_text(encoding="utf-8"))
    hm = cyc_cfg.get("hair_material", {})
    with np.load(stored / params["strands_npz"]) as z:
        strands = z["strands"].astype(np.float32)
        radius_scale = z["strand_radius_scale"].astype(np.float32) if "strand_radius_scale" in z.files else None
    res = parity_ablation(case, strands, stored / "02_track1_cycles", cyc_cfg["prefix"] + "_mask_", root_radius_m=float(hm.get("root_radius_m", 0.000105)), tip_radius_m=float(hm.get("tip_radius_m", 0.000042)), radius_scale=radius_scale)
    out_dir = run_dir_for(args.run_id, args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parity_ablation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[{args.run}] Cycles curve radius {res['cycles_radius_m'][0] * 1e3:.3f} -> {res['cycles_radius_m'][1] * 1e3:.3f} mm; Gaussian coverage versus the Cycles hair mask (thresholds 0.5)")
    if res["radius_scale"]:
        print(f"   stored per-point radius scale: {res['radius_scale']}")
    for name, sm in res["summary"].items():
        print(f"   {name:52s} mean IoU {sm['mean_iou_vs_cycles']:.4f}  worst {sm['worst_iou_vs_cycles']:.4f}  area x{sm['mean_area_ratio']:.3f}  silhouette offset {sm['mean_signed_distance_median_px']:+.2f} px")
    return 0


def _cmd_replay_compare(args: argparse.Namespace) -> int:
    from moppet.hairbench.baseline_table import TRACK_NAMES, aggregate_by_split, compare_sources, rows_from_legacy_report
    from moppet.hairbench.freeze import STORED_BASELINE_REL
    from moppet.hairbench.replay import RUNS_REL, require_successful_replay

    root = package_root()
    rs = json.loads(Path(args.spec).read_text(encoding="utf-8"))["runs"][args.run]
    stored_p = sorted((root / STORED_BASELINE_REL / args.run).glob("*report*.json"))[0]
    replay_dir = root / RUNS_REL / args.run_id / args.run
    replay_p = sorted((replay_dir / "output").glob("*report*.json"))[0]
    stored, replay = (json.loads(p.read_text(encoding="utf-8")) for p in (stored_p, replay_p))
    dev = list(rs.get("dev_validation_views", []))
    views = list(dict.fromkeys(v for key in TRACK_NAMES for v in stored.get(f"{key}_per_view", {})))
    fit = rs["fit_views"] if isinstance(rs.get("fit_views"), list) else [v for v in views if v not in dev]
    kw = dict(run=args.run, fit_views=fit, dev_validation_views=dev)
    rows = rows_from_legacy_report(stored, source="reported", **kw) + rows_from_legacy_report(replay, source="replay", **kw)
    agg = {(a["source"], a["track"], a["split"], a["metric"]): a for a in aggregate_by_split(rows)}
    status = require_successful_replay(replay_dir)
    doc = {"run": args.run, "run_id": args.run_id, "elapsed_s": {"stored": stored.get("elapsed_s"), "replay": status["elapsed_s"]}, "gpu_peak": status["gpu_peak"], "split_means": [], "largest_per_view_hair_iou_change": None}
    print(f"[{args.run} {args.run_id}] {status['elapsed_s']:.0f} s (stored {stored.get('elapsed_s')} s), peak GPU {status['gpu_peak']}")
    for (source, track, split, metric), a in sorted(agg.items()):
        if source != "reported" or metric not in ("hair_iou", "skin_bleed_pct", "hair_dE_palette", "psnr_hair"):
            continue
        b = agg.get(("replay", track, split, metric))
        if b is None:
            continue
        doc["split_means"].append({"track": track, "split": split, "metric": metric, "stored": a["mean"], "replay": b["mean"], "delta": b["mean"] - a["mean"], "n_views": a["n_views"]})
        print(f"   {track:9s} {split:15s} {metric:16s} {a['mean']:9.4f} -> {b['mean']:9.4f} ({b['mean'] - a['mean']:+.4f})")
    cmp_rows = [c for c in compare_sources(rows, "reported", "replay") if c["delta"] is not None and c["metric"] == "hair_iou"]
    if cmp_rows:
        w = max(cmp_rows, key=lambda c: abs(c["delta"]))
        doc["largest_per_view_hair_iou_change"] = w
        print(f"   largest per-view hair IoU change: {w['track']} {w['view']} [{w['split']}] {w['a']:.4f} -> {w['b']:.4f}")
    out = root / "benchmarks" / "hair" / "baseline" / "replays" / f"{args.run}_{args.run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


def _cmd_blend_paths(args: argparse.Namespace) -> int:
    from moppet.hairbench.blendpaths import blend_file_references, references_outside

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    wt = Path(man["worktree_root"])
    doc: dict = {"worktree_root": str(wt), "files": {}}
    n_out = 0
    for e in man["mirror"]["files"]:
        if not e["dst"].lower().endswith(".blend"):
            continue
        refs = blend_file_references(e["dst"])
        outside = references_outside(refs, [wt])
        n_out += len(outside)
        rel = Path(e["dst"]).relative_to(wt).as_posix()
        doc["files"][rel] = {"references": len(refs), "packed": sum(1 for r in refs if r["packed"]), "outside_the_mirror": outside}
        print(f"{rel}: {len(refs)} file references, {sum(1 for r in refs if r['packed'])} packed, {len(outside)} outside the mirror")
        for r in outside:
            print(f"   {r['kind']} {r['name']}: {r['abspath']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 1 if n_out else 0


def _cmd_volume_evidence(args: argparse.Namespace) -> int:
    import numpy as np

    from moppet.hair.pipeline_v3 import build_acceptance_volume
    from moppet.hairbench.camera import Camera
    from moppet.hairbench.extent import radial_extent_error
    from moppet.hairbench.runs import run_dir_for
    from moppet.hairbench.volume_evidence import distance_by_zone, front_share_by_zone, front_surface_mask, hull_against_truth, occupancy_from_points, voxel_centers, write_slice_sheet

    root = package_root()
    case = load_case(args.case)
    fit = args.fit_views or [v for v, d in case["views"].items() if d["split"] == "fit"]
    out_dir = run_dir_for(args.run_id, case["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    vol, body_sdf, inp, cfg = build_acceptance_volume(case, fit, overrides=_parse_overrides(args.set), root=root)
    hull, body = np.asarray(vol.occ_hair_only, bool), np.asarray(vol.occ_nonhair_body, bool)
    spacing = (np.asarray(vol.bbox_max, np.float64) - np.asarray(vol.bbox_min, np.float64)) / (vol.grid_res - 1)
    cams = [Camera(K=v.K, R=v.R, t=v.t, width=v.width, height=v.height) for v in inp.views]
    front = front_surface_mask(hull, vol.bbox_min, vol.bbox_max, cams, depth_tolerance_m=1.5 * float(spacing.max()), occluder_depths=[v.bare_depth for v in inp.views])
    center = np.asarray(case["head_center"], np.float64)
    doc: dict = {
        "case": case["name"], "fit_views": list(fit), "grid_res": int(vol.grid_res), "voxel_spacing_mm": [float(x * 1e3) for x in spacing],
        "front_surface_tolerance_mm": 1.5 * float(spacing.max()) * 1e3,
        "seen_and_unseen": front_share_by_zone(hull, front, vol.bbox_min, vol.bbox_max, center=center),
        "hull_reach_from_head": distance_by_zone(body_sdf, hull, vol.bbox_min, vol.bbox_max, center=center),
        "hull_volume_cm3": float(hull.sum() * np.prod(spacing) * 1e6),
    }
    truth = None
    gt = (case.get("synthetic") or {}).get("ground_truth_strands")
    if gt:
        strands = np.load(root / gt)["strands"].astype(np.float64)
        dense = np.concatenate([strands[:, :-1] + (strands[:, 1:] - strands[:, :-1]) * f for f in np.linspace(0.0, 1.0, 8, endpoint=False)] + [strands[:, -1:]], axis=1)
        truth = occupancy_from_points(dense.reshape(-1, 3), vol.bbox_min, vol.bbox_max, vol.grid_res)
        doc["hull_against_true_hair"] = hull_against_truth(hull, truth, vol.bbox_min, vol.bbox_max, center=center)
        doc["hull_radial_extent_vs_true_hair"] = radial_extent_error(voxel_centers(vol.bbox_min, vol.bbox_max, vol.grid_res)[hull], dense.reshape(-1, 3), center)
    doc["slices"] = write_slice_sheet(out_dir / "volume_slices.png", hull, body, front, vol.bbox_min, vol.bbox_max, truth=truth)
    (out_dir / "volume_evidence.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    a = doc["seen_and_unseen"]["all"]
    print(f"{case['name']} [{args.run_id}] hull {doc['hull_volume_cm3']:.0f} cm3, {a['hull_voxels']} voxels; {a['front_surface_voxels']} are the first thing a fit view meets; unobserved share {a['unobserved_share']:.3f}")
    for z, r in doc["seen_and_unseen"]["zones"].items():
        h = doc["hull_reach_from_head"]["zones"][z]
        line = f"   {z:16s} hull {r['hull_voxels']:7d}  unobserved {r['unobserved_share']:.3f}  reach from the head p50 {h['p50_mm']:5.1f} p95 {h['p95_mm']:5.1f} max {h['max_mm']:5.1f} mm" if r["hull_voxels"] else f"   {z:16s} hull       0"
        if truth is not None:
            t = doc["hull_against_true_hair"]["zones"][z]
            e = doc["hull_radial_extent_vs_true_hair"]["zones"].get(z, {})
            line += f"  | true hair {t['true_voxels']:6d} voxels, hull that is hair {t['hull_that_is_hair']:.3f}, hair inside hull {t['hair_inside_hull']:.3f}, hull extent beyond the hair {e.get('mean_signed_mm', float('nan')):+.1f} mm"
        print(line)
    return 0


def _cmd_synth_case(args: argparse.Namespace) -> int:
    import numpy as np

    from moppet.core.paths import package_root
    from moppet.hairbench.cases import validate_case
    from moppet.hairbench.synth import build_synthetic_case

    root = package_root()
    source = load_case(args.source_case)
    if args.groom:
        from moppet.hair.groom import load_groom

        strands = load_groom(Path(args.groom)).strands
    else:
        with np.load(args.strands) as z:
            strands = z[args.key].astype(np.float32)
    manifest = root / "benchmarks" / "hair" / "manifests" / "cases" / f"{args.name}.json"
    if manifest.exists():
        raise SystemExit(f"case manifest already exists: {manifest}")
    case = build_synthetic_case(source, strands, name=args.name, data_dir=root / "benchmarks" / "hair" / "data" / "synth", root=root)
    case["synthetic"]["built_with"] = " ".join(sys.argv[1:])
    problems = validate_case(case, root=root)
    if problems:
        raise SystemExit("synthetic case is not valid: " + "; ".join(problems))
    manifest.write_text(json.dumps(case, indent=1), encoding="utf-8")
    print(f"wrote {manifest} ({len(case['views'])} views, {len(strands)} strands); files under benchmarks/hair/data/synth/{args.name}")
    return 0


def _load_runs(case_name: str, run_ids: list[str]) -> list[dict]:
    from moppet.hairbench.runs import run_dir_for

    return [json.loads((run_dir_for(r, case_name) / "metrics.json").read_text(encoding="utf-8")) for r in run_ids]


def _cmd_spread(args: argparse.Namespace) -> int:
    from moppet.hairbench.compare import METRICS, run_spread

    case_name = load_case(args.case)["name"]
    sp = run_spread(_load_runs(case_name, args.runs))
    print(f"{case_name}: spread of {sp['n_runs']} runs ({', '.join(args.runs)})")
    for v, row in sp["views"].items():
        cells = "  ".join(f"{m} {row[m]['min']:.4f}..{row[m]['max']:.4f} (range {row[m]['range']:.4f})" for m in METRICS if m in row)
        print(f"   {v:28s} {'fit   ' if row['seen'] else 'unseen'} {cells}")
    print("   largest range: " + "; ".join(f"{m} {sp['max_range'][m]:.4f} ({sp['max_range_view'][m]})" for m in sp["max_range"]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"case": case_name, "runs": args.runs, **sp}, indent=1), encoding="utf-8")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from moppet.hairbench.compare import METRICS, compare_repeats, compare_runs, single_run_noise

    case_name = load_case(args.case)["name"]
    base, cand = _load_runs(case_name, args.baseline), _load_runs(case_name, args.candidate)
    if len(base) >= 3 and len(cand) >= 3:
        cmp = compare_repeats(base, cand)
        print(f"{case_name}: {len(base)} runs of {args.baseline[0]} -> {len(cand)} runs of {args.candidate[0]}  (a view is better or worse only if the two sets of repeats do not overlap)")
        for r in cmp["views"]:
            cells = "  ".join(f"{m} {r[m]['baseline']['mean']:.3f}->{r[m]['candidate']['mean']:.3f} ({r[m]['delta_of_means']:+.3f}, {r[m]['verdict']})" for m in METRICS if m in r)
            print(f"   {r['view']:28s} {'fit   ' if r['seen'] else 'unseen'} {cells}")
        for m in METRICS:
            print(f"   {m}: better {cmp[m]['better_views']}, worse {cmp[m]['worse_views']}, overlapping {cmp[m]['overlapping_views']}")
    elif len(base) == 1 and len(cand) == 1:
        spread = json.loads(Path(args.spread).read_text(encoding="utf-8")) if args.spread else None
        try:
            noise = single_run_noise(args.noise, spread)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        cmp = compare_runs(base[0], cand[0], noise=noise)
        print(f"{case_name}: {args.baseline[0]} -> {args.candidate[0]}  (noise band {noise:.4f}, {'stated' if args.noise is not None else 'largest hair IoU range in ' + args.spread})")
        for r in cmp["views"]:
            cells = "  ".join(f"{m} {r[m]['baseline']:.3f}->{r[m]['candidate']:.3f} ({r[m]['delta']:+.3f})" for m in METRICS if m in r)
            print(f"   {r['view']:28s} {'fit   ' if r['seen'] else 'unseen'} {cells}")
        h = cmp["hair_iou"]
        print(f"   hair IoU: fitted views mean {h['seen_mean_delta']:+.4f}, unseen views mean {h['unseen_mean_delta']:+.4f}; improved {h['improved_views']}, regressed {h['regressed_views']}")
    else:
        print("error: give one baseline and one candidate run, or at least three repeats of each", file=sys.stderr)
        return 2
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"case": case_name, "baseline": args.baseline, "candidate": args.candidate, **cmp}, indent=1), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hairbench")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze", help="mirror baseline inputs, drivers and stored outputs into this checkout")
    p.add_argument("--spec", required=True)
    p.add_argument("--out", required=True, help="where to write the freeze manifest (json)")
    p.set_defaults(func=_cmd_freeze)
    p = sub.add_parser("verify", help="re-hash a frozen mirror against its manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--sources", action="store_true", help="also re-hash the original source files (detects drift)")
    p.set_defaults(func=_cmd_verify)
    p = sub.add_parser("replay", help="run one frozen legacy driver and collect its outputs under a run id")
    p.add_argument("--manifest", required=True, help="freeze manifest written by 'freeze'")
    p.add_argument("--run", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--timeout", type=float, default=None, help="seconds; the driver is killed after this")
    p.add_argument("--allow-dirty", action="store_true", help="replay although tracked source files have uncommitted changes (they are recorded in status.json)")
    p.set_defaults(func=_cmd_replay)
    p = sub.add_parser("case-from-step0", help="convert a legacy step-0 report into a benchmark case manifest")
    p.add_argument("--step0", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--character", required=True)
    p.add_argument("--fit", nargs="+", required=True)
    p.add_argument("--dev", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_case_from_step0)
    p = sub.add_parser("evaluate-renders", help="score a folder of rendered views against a case with the standard metrics")
    p.add_argument("--case", required=True)
    p.add_argument("--renders-dir", required=True)
    p.add_argument("--prefix", required=True, help="file name prefix: <prefix><view>.png and <prefix>mask_<view>.png or <prefix>alpha_<view>.npy")
    p.add_argument("--label", required=True)
    p.add_argument("--pred-threshold", type=float, default=0.5)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_evaluate_renders)
    p = sub.add_parser("reference-consistency", help="check a case's views against each other and against the fitted head")
    p.add_argument("--case", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grid-res", type=int, default=144)
    p.add_argument("--half-extent", type=float, nargs=3, default=[0.24, 0.26, 0.32])
    p.add_argument("--write-confidence", action="store_true", help="write per-view confidence masks and record them in the case")
    p.set_defaults(func=_cmd_reference_consistency)
    p = sub.add_parser("reconstruct", help="reconstruct a groom from a case with the general pipeline, render and score every view")
    p.add_argument("--case", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--fit-views", nargs="+", default=None, help="subset of the case's fit views to use (default: all of them)")
    p.add_argument("--set", action="append", default=None, metavar="KEY=VALUE", help="override a reconstruction setting (repeatable), e.g. voxel_spacing=per_axis")
    p.add_argument("--require-clean", action="store_true", help="refuse to run if src/ or blender/ differ from the commit (for runs that are compared with each other)")
    p.set_defaults(func=_cmd_reconstruct)
    p = sub.add_parser("evaluate-strands", help="render and score an existing strand file with the coverage renderer")
    p.add_argument("--case", required=True)
    p.add_argument("--strands", required=True, help=".npz holding an (N, P, 3) array")
    p.add_argument("--key", default="strands")
    p.add_argument("--run-id", required=True)
    p.add_argument("--fit-views", nargs="+", default=None)
    p.set_defaults(func=_cmd_evaluate_strands)
    p = sub.add_parser("rerender-stored", help="re-render a stored legacy run's state through both Gaussian tracks and compare with the stored images and report")
    p.add_argument("--run", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--params", default="benchmarks/hair/manifests/legacy_render_params.json")
    p.add_argument("--cycles", action="store_true", help="re-render Track 1 with Blender Cycles from the stored config instead of the Gaussian tracks")
    p.set_defaults(func=_cmd_rerender_stored)
    p = sub.add_parser("baseline-table", help="write baseline/metrics.csv and baseline/manifest.json from stored reports and re-render reports")
    p.add_argument("--spec", default="benchmarks/hair/manifests/dev_baseline_spec.json")
    p.add_argument("--freeze", default="benchmarks/hair/manifests/dev_baseline_freeze.json")
    p.add_argument("--rerender-run-id", default="baseline-00-rerender")
    p.add_argument("--out-dir", default="benchmarks/hair/baseline")
    p.set_defaults(func=_cmd_baseline_table)
    p = sub.add_parser("protocol", help="reconstruct a case from every protocol view subset (leave-one-out, quadrant, budgets) and score each")
    p.add_argument("--case", required=True)
    p.add_argument("--run-id-prefix", required=True)
    p.add_argument("--only", nargs="+", default=None, help="subset names to run (default: all)")
    p.add_argument("--list", action="store_true", help="print the subsets and exit")
    p.add_argument("--set", action="append", default=None, metavar="KEY=VALUE", help="override a reconstruction setting for every subset run (repeatable)")
    p.set_defaults(func=_cmd_protocol)
    p = sub.add_parser("case-labels", help="render depth-aware ear labels of the bare head into a case")
    p.add_argument("--case", required=True)
    p.set_defaults(func=_cmd_case_labels)
    p = sub.add_parser("protocol-summary", help="tabulate the protocol runs of a case: every view, seen or unseen, per subset")
    p.add_argument("--case", required=True)
    p.add_argument("--run-id-prefix", required=True)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_protocol_summary)
    p = sub.add_parser("parity-ablation", help="stored strands through Gaussian coverage variants versus the stored Cycles hair mask")
    p.add_argument("--run", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--params", default="benchmarks/hair/manifests/legacy_render_params.json")
    p.set_defaults(func=_cmd_parity_ablation)
    p = sub.add_parser("replay-compare", help="compare a finished replay's report with the stored report of the same run")
    p.add_argument("--run", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--spec", default="benchmarks/hair/manifests/dev_baseline_spec.json")
    p.set_defaults(func=_cmd_replay_compare)
    p = sub.add_parser("blend-paths", help="list files the mirrored .blend files refer to outside the mirror (runs Blender)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_blend_paths)
    p = sub.add_parser("volume-evidence", help="build a case's acceptance volume and report what it is made of (slices, seen/unseen, against true hair)")
    p.add_argument("--case", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--fit-views", nargs="+", default=None)
    p.add_argument("--set", action="append", default=None, metavar="KEY=VALUE")
    p.set_defaults(func=_cmd_volume_evidence)
    p = sub.add_parser("synth-case", help="build a synthetic case: a known groom seen through an existing case's cameras and from an orbit")
    p.add_argument("--source-case", required=True)
    p.add_argument("--name", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--groom", help="a groom saved by a run (path without extension, e.g. .../groom)")
    g.add_argument("--strands", help="an .npz holding the strands")
    p.add_argument("--key", default="strands")
    p.set_defaults(func=_cmd_synth_case)
    p = sub.add_parser("compare", help="compare candidate run(s) with baseline run(s) of the same case and fit views")
    p.add_argument("--case", required=True)
    p.add_argument("--baseline", required=True, nargs="+", help="one run id, or at least three repeats")
    p.add_argument("--candidate", required=True, nargs="+", help="one run id, or at least three repeats")
    p.add_argument("--noise", type=float, default=None, help="single runs: changes smaller than this are within noise")
    p.add_argument("--spread", default=None, help="single runs: a file written by 'hairbench spread'; its largest hair IoU range is the noise band")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_compare)
    p = sub.add_parser("spread", help="run-to-run spread of at least three repeats of one configuration")
    p.add_argument("--case", required=True)
    p.add_argument("--runs", required=True, nargs="+", help="run ids of the repeats")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_spread)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
