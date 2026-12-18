"""Which view subsets a case is reconstructed from: leave-one-view-out, leave-a-quadrant-out, input budgets.

Subsets are derived from the solved camera positions, never from view names. Only ``fit`` views can be in
a subset; every view not in it (other fit views and all development-validation views) is scored as unseen.
"""

from __future__ import annotations

import numpy as np

FRONTAL_HALF_ANGLE_DEG = 45.0
POSTERIOR_FROM_DEG = 135.0


def camera_yaw_deg(view: dict, head_center) -> float:
    """Yaw of a camera around the head: 0 in front of the face (-Y), +90 at the character's left (+X)."""
    r = np.asarray(view["R"], dtype=np.float64)
    d = -r.T @ np.asarray(view["t"], dtype=np.float64) - np.asarray(head_center, dtype=np.float64)
    return float(np.degrees(np.arctan2(d[0], -d[1])))


def protocol_subsets(case: dict) -> dict[str, list[str]]:
    fit = [v for v, d in case["views"].items() if d["split"] == "fit"]
    yaw = {v: camera_yaw_deg(case["views"][v], case["head_center"]) for v in fit}
    subs: dict[str, list[str]] = {"full": list(fit)}
    seen = {tuple(fit)}

    def add(name: str, views: list[str]) -> None:
        if views and tuple(views) not in seen:
            subs[name] = views
            seen.add(tuple(views))

    for v in fit:
        add(f"loo-{v}", [u for u in fit if u != v])
    add("no-frontal", [v for v in fit if abs(yaw[v]) > FRONTAL_HALF_ANGLE_DEG])
    add("no-posterior", [v for v in fit if abs(yaw[v]) < POSTERIOR_FROM_DEG])
    if fit:
        most_frontal = min(fit, key=lambda v: abs(yaw[v]))
        add("n1", [most_frontal])
        most_lateral = min(fit, key=lambda v: abs(abs(yaw[v]) - 90.0))
        add("n2", [v for v in fit if v in (most_frontal, most_lateral)])
    return subs


def protocol_table(runs: dict[str, dict], *, metric: str = "hair_iou") -> list[dict]:
    """One row per subset run: the metric in every view, flagged seen/unseen, and seen/unseen means."""
    rows: list[dict] = []
    for subset, m in runs.items():
        fit = set(m["fit_views"])
        views = {v: (r["masks"][metric]["value"], v in fit) for v, r in m["per_view"].items() if metric in r["masks"]}
        seen = [x for x, s in views.values() if s]
        unseen = {v: x for v, (x, s) in views.items() if not s}
        row = {
            "subset": subset, "views": views, "n_seen": len(seen), "n_unseen": len(unseen),
            "seen_mean": float(np.mean(seen)) if seen else float("nan"),
            "unseen_mean": float(np.mean(list(unseen.values()))) if unseen else float("nan"),
            "unseen_worst_view": None, "unseen_worst": float("nan"),
        }
        if unseen:
            lower_is_better = metric in ("skin_false_hair", "hair_outside_target", "ear_false_hair")
            wv = (max if lower_is_better else min)(unseen, key=lambda v: unseen[v])
            row["unseen_worst_view"], row["unseen_worst"] = wv, unseen[wv]
        rows.append(row)
    return rows


def leave_one_out_scores(runs: dict[str, dict], *, metric: str = "hair_iou") -> dict[str, dict]:
    """For every view that has a ``loo-<view>`` run: its score when left out and when seen by the full fit."""
    out: dict[str, dict] = {}
    full = runs.get("full")
    for subset, m in runs.items():
        if not subset.startswith("loo-"):
            continue
        view = subset[len("loo-"):]
        if view not in m["per_view"]:
            continue
        out[view] = {
            "left_out": m["per_view"][view]["masks"][metric]["value"],
            "seen_in_full": full["per_view"][view]["masks"][metric]["value"] if full else float("nan"),
        }
    return out


def unseen_ranges(runs: dict[str, dict], metric: str) -> tuple[float, float]:
    """Smallest and largest value of ``metric`` over every (run, view) pair in which the fit did not see the view."""
    vals = [x for r in protocol_table(runs, metric=metric) for x, seen in r["views"].values() if not seen and np.isfinite(x)]
    return (float(min(vals)), float(max(vals))) if vals else (float("nan"), float("nan"))


def unseen_sentence(runs: dict[str, dict]) -> str:
    """One sentence with the range of each headline metric in unseen views, each named as the metric it is."""
    iou, skin, outside = (unseen_ranges(runs, m) for m in ("hair_iou", "skin_false_hair", "hair_outside_target"))
    return (
        f"In views the fit did not see: hair IoU {iou[0]:.3f}–{iou[1]:.3f}; "
        f"false hair on visible skin {skin[0] * 100:.1f}–{skin[1] * 100:.1f} %; "
        f"predicted hair outside the reference hair {outside[0] * 100:.1f}–{outside[1] * 100:.1f} %."
    )
