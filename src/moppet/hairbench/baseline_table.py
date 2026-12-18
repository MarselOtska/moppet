"""Turn legacy hair run reports into one flat table, and compare two sources of the same run.

A legacy report holds ``track{1,2,3}_per_view`` dictionaries plus pre-averaged summaries. Only the
per-view numbers are read here; every mean is recomputed from them, per split, with its view count and
its worst view, so that an average can always be traced back to the views it was taken over.
"""

from __future__ import annotations

from collections import defaultdict

TRACK_NAMES = {"track1": "cycles", "track2": "gaussian", "track3": "bishop"}
HIGHER_IS_BETTER = frozenset({"hair_iou", "fg_iou", "psnr_full", "psnr_hair"})


def rows_from_legacy_report(
    report: dict,
    *,
    run: str,
    source: str,
    fit_views: list[str],
    dev_validation_views: list[str],
) -> list[dict]:
    fit, dev = set(fit_views), set(dev_validation_views)
    rows: list[dict] = []
    for key, track in TRACK_NAMES.items():
        per_view = report.get(f"{key}_per_view")
        if not isinstance(per_view, dict):
            continue
        for view, metrics in per_view.items():
            if view in fit:
                split = "fit"
            elif view in dev:
                split = "dev_validation"
            else:
                raise ValueError(f"view {view!r} of run {run!r} is in neither the fit nor the dev-validation split")
            for metric, value in metrics.items():
                rows.append({"run": run, "source": source, "track": track, "view": view, "split": split, "metric": metric, "value": float(value)})
    return rows


def aggregate_by_split(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["run"], r["source"], r["track"], r["split"], r["metric"])].append(r)
    out: list[dict] = []
    for (run, source, track, split, metric), rs in groups.items():
        values = [r["value"] for r in rs]
        worst_row = (min if metric in HIGHER_IS_BETTER else max)(rs, key=lambda r: r["value"])
        out.append(
            {
                "run": run, "source": source, "track": track, "split": split, "metric": metric,
                "mean": sum(values) / len(values), "n_views": len(values),
                "worst": worst_row["value"], "worst_view": worst_row["view"],
            }
        )
    return out


def compare_sources(rows: list[dict], source_a: str, source_b: str) -> list[dict]:
    """Per (run, track, view, metric): value in ``source_a``, in ``source_b`` and ``b - a``."""

    def _index(source: str) -> dict[tuple, dict]:
        return {(r["run"], r["track"], r["view"], r["metric"]): r for r in rows if r["source"] == source}

    a, b = _index(source_a), _index(source_b)
    out: list[dict] = []
    for key in list(a) + [k for k in b if k not in a]:
        ra, rb = a.get(key), b.get(key)
        ref = ra or rb
        assert ref is not None
        both = ra is not None and rb is not None
        out.append(
            {
                "run": key[0], "track": key[1], "view": key[2], "split": ref["split"], "metric": key[3],
                "a": ra["value"] if ra else None,
                "b": rb["value"] if rb else None,
                "delta": (rb["value"] - ra["value"]) if both else None,
                "only_in": None if both else (source_a if ra else source_b),
            }
        )
    return out
