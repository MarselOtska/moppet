"""Compare a candidate run with a baseline run of the same case and the same fit views."""

from __future__ import annotations

import numpy as np

METRICS = ("hair_iou", "skin_false_hair", "hair_outside_target")
HIGHER_IS_BETTER = {"hair_iou": True, "skin_false_hair": False, "hair_outside_target": False}


def compare_runs(baseline: dict, candidate: dict, *, noise: float) -> dict:
    """Per-view changes of the main overlap metrics, and which views moved by more than ``noise``.

    ``noise`` is the run-to-run spread of the pipeline being changed; a view whose hair IoU moves by less
    is reported as within noise, never as an improvement or a regression.
    """
    if list(baseline["fit_views"]) != list(candidate["fit_views"]):
        raise ValueError(f"runs were fitted on different fit views: {baseline['fit_views']} vs {candidate['fit_views']}")
    fit = set(baseline["fit_views"])
    views = []
    for v in baseline["per_view"]:
        if v not in candidate["per_view"]:
            continue
        row: dict = {"view": v, "seen": v in fit}
        for m in METRICS:
            a = baseline["per_view"][v]["masks"].get(m)
            b = candidate["per_view"][v]["masks"].get(m)
            if a is None or b is None:
                continue
            row[m] = {"baseline": a["value"], "candidate": b["value"], "delta": b["value"] - a["value"]}
        views.append(row)
    out: dict = {"noise": noise, "fit_views": list(baseline["fit_views"]), "views": views}
    for m in METRICS:
        rows = [r for r in views if m in r]
        sign = 1.0 if HIGHER_IS_BETTER[m] else -1.0
        gain = {r["view"]: sign * r[m]["delta"] for r in rows}
        seen = [r[m]["delta"] for r in rows if r["seen"]]
        unseen = [r[m]["delta"] for r in rows if not r["seen"]]
        out[m] = {
            "improved_views": [v for v, g in gain.items() if g > noise],
            "regressed_views": [v for v, g in gain.items() if g < -noise],
            "within_noise_views": [v for v, g in gain.items() if abs(g) <= noise],
            "seen_mean_delta": float(np.mean(seen)) if seen else float("nan"),
            "unseen_mean_delta": float(np.mean(unseen)) if unseen else float("nan"),
        }
    return out


def _same_fit_views(runs: list[dict]) -> list[str]:
    fit = list(runs[0]["fit_views"])
    for r in runs[1:]:
        if list(r["fit_views"]) != fit:
            raise ValueError(f"runs were fitted on different fit views: {fit} vs {r['fit_views']}")
    return fit


def _stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {"values": [float(x) for x in a], "min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "range": float(a.max() - a.min())}


def run_spread(repeats: list[dict]) -> dict:
    """Run-to-run spread of one configuration: per view and metric, the values of every repeat and their range.

    Needs at least three runs: the range of two runs is one difference, which says little about a third.
    """
    if len(repeats) < 3:
        raise ValueError(f"a spread needs at least 3 repeats of the same configuration, got {len(repeats)}")
    fit = _same_fit_views(repeats)
    views: dict = {}
    for v in repeats[0]["per_view"]:
        row: dict = {"seen": v in set(fit)}
        for m in METRICS:
            vals = [r["per_view"][v]["masks"][m]["value"] for r in repeats if v in r["per_view"] and m in r["per_view"][v]["masks"]]
            if len(vals) == len(repeats) and np.all(np.isfinite(vals)):
                row[m] = _stats(vals)
        views[v] = row
    out: dict = {"n_runs": len(repeats), "fit_views": fit, "views": views, "max_range": {}, "max_range_view": {}}
    for m in METRICS:
        ranges = {v: row[m]["range"] for v, row in views.items() if m in row}
        if ranges:
            worst = max(ranges, key=lambda v: ranges[v])
            out["max_range"][m], out["max_range_view"][m] = ranges[worst], worst
    return out


def compare_repeats(baseline_repeats: list[dict], candidate_repeats: list[dict]) -> dict:
    """Compare two configurations that were each run several times.

    A view is ``better`` only if every candidate repeat beats every baseline repeat (``gap`` > 0 is the
    distance between the two ranges), ``worse`` in the opposite case, and ``overlapping`` otherwise: then
    the data do not separate the two configurations in that view, whatever the means say.
    """
    b, c = run_spread(baseline_repeats), run_spread(candidate_repeats)
    if b["fit_views"] != c["fit_views"]:
        raise ValueError(f"runs were fitted on different fit views: {b['fit_views']} vs {c['fit_views']}")
    out: dict = {"n_baseline": b["n_runs"], "n_candidate": c["n_runs"], "fit_views": b["fit_views"], "views": []}
    lists = {m: {"better_views": [], "worse_views": [], "overlapping_views": []} for m in METRICS}
    for v, brow in b["views"].items():
        if v not in c["views"]:
            continue
        row: dict = {"view": v, "seen": brow["seen"]}
        for m in METRICS:
            if m not in brow or m not in c["views"][v]:
                continue
            bs, cs = brow[m], c["views"][v][m]
            if HIGHER_IS_BETTER[m]:
                up, down = cs["min"] - bs["max"], bs["min"] - cs["max"]
            else:
                up, down = bs["min"] - cs["max"], cs["min"] - bs["max"]
            verdict = "better" if up > 0 else "worse" if down > 0 else "overlapping"
            row[m] = {"baseline": bs, "candidate": cs, "delta_of_means": cs["mean"] - bs["mean"], "gap": up if up > 0 else -down if down > 0 else 0.0, "verdict": verdict}
            lists[m][f"{verdict}_views"].append(v)
        out["views"].append(row)
    out.update(lists)
    return out


def single_run_noise(noise: float | None, spread: dict | None) -> float:
    """The band below which a single-run difference is not a result: stated, or the measured hair IoU spread."""
    if noise is not None:
        return float(noise)
    if spread is not None:
        return float(spread["max_range"]["hair_iou"])
    raise ValueError("comparing single runs needs the run-to-run spread: pass --spread <file written by 'hairbench spread'> or --noise")
