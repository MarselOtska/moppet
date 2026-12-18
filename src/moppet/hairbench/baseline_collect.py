"""Assemble the /goal 00 baseline table: what each stored run reported, and what a re-render gives now."""

from __future__ import annotations

import json
from pathlib import Path

from moppet.hairbench.baseline_table import TRACK_NAMES, compare_sources, rows_from_legacy_report

_RERENDER_TRACK = {"cylindrical": "gaussian", "bishop": "bishop"}


def _split_lists(run_spec: dict, report: dict) -> tuple[list[str], list[str]]:
    fit = run_spec.get("fit_views")
    dev = list(run_spec.get("dev_validation_views", []))
    if not isinstance(fit, list):
        views = [v for key in TRACK_NAMES for v in report.get(f"{key}_per_view", {})]
        fit = [v for v in dict.fromkeys(views) if v not in dev]
    return fit, dev


def collect_baseline_rows(spec: dict, *, stored_root: Path | str, rerender_root: Path | str | None = None) -> list[dict]:
    stored_root = Path(stored_root)
    rows: list[dict] = []
    for run, rs in spec["runs"].items():
        rep_p = stored_root / run / rs["report"]
        if not rep_p.exists():
            continue
        report = json.loads(rep_p.read_text(encoding="utf-8"))
        fit, dev = _split_lists(rs, report)
        rows += rows_from_legacy_report(report, run=run, source="reported", fit_views=fit, dev_validation_views=dev)
        if rerender_root is None:
            continue
        split_of = {**{v: "fit" for v in fit}, **{v: "dev_validation" for v in dev}}
        rdir = Path(rerender_root) / run
        sources = []
        if (rdir / "rerender_report.json").exists():
            g = json.loads((rdir / "rerender_report.json").read_text(encoding="utf-8"))
            sources += [(_RERENDER_TRACK[t], g[t]["per_view"]) for t in _RERENDER_TRACK if t in g]
        if (rdir / "rerender_cycles_report.json").exists():
            sources.append(("cycles", json.loads((rdir / "rerender_cycles_report.json").read_text(encoding="utf-8"))["per_view"]))
        for track, per_view in sources:
            for view, entry in per_view.items():
                for metric, value in entry["legacy_metrics"].items():
                    rows.append({"run": run, "source": "rerendered", "track": track, "view": view, "split": split_of[view], "metric": metric, "value": float(value)})
    return rows


def reproduction_summary(rows: list[dict]) -> list[dict]:
    """Per run and backend: how far the re-rendered legacy metrics are from the reported ones."""
    out: list[dict] = []
    cmp_rows = compare_sources(rows, "reported", "rerendered")
    keys = sorted({(r["run"], r["track"]) for r in rows if r["source"] == "reported"})
    for run, track in keys:
        both = [c for c in cmp_rows if c["run"] == run and c["track"] == track and c["delta"] is not None]
        worst: dict[str, float] = {}
        for c in both:
            worst[c["metric"]] = max(worst.get(c["metric"], 0.0), abs(c["delta"]))
        out.append({"run": run, "track": track, "status": "re-rendered" if both else "not re-rendered", "n_values_compared": len(both), "worst_abs_delta": worst})
    return out
