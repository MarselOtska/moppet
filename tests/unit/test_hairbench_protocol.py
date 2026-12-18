"""View-subset protocol: leave-one-view-out, leave-a-quadrant-out and input budgets, chosen from camera geometry."""

from __future__ import annotations

import numpy as np

from moppet.hairbench.protocol import camera_yaw_deg, protocol_subsets

HC = [0.0, 0.0, 1.6]


def _view(yaw_deg: float, split: str = "fit") -> dict:
    """A camera 1 m from the head centre at the given yaw (0 = in front of the face at -Y, +90 = character's left)."""
    a = np.radians(yaw_deg)
    c = np.array(HC) + np.array([np.sin(a), -np.cos(a), 0.0])
    z = (np.array(HC) - c) / np.linalg.norm(np.array(HC) - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return {"split": split, "R": r.tolist(), "t": (-r @ c).tolist(), "K": [[1000, 0, 256], [0, 1000, 256], [0, 0, 1]], "width": 512, "height": 512}


CASE = {
    "name": "demo", "head_center": HC,
    "views": {"front": _view(2), "three_q": _view(-30), "side": _view(-70), "rear_q": _view(-137, "dev_validation"), "back": _view(178)},
}


def test_camera_yaw_is_zero_in_front_of_the_face_and_signed_toward_the_characters_left() -> None:
    assert abs(camera_yaw_deg(_view(0), HC)) < 1e-6
    assert abs(camera_yaw_deg(_view(90), HC) - 90.0) < 1e-6
    assert abs(camera_yaw_deg(_view(-137), HC) + 137.0) < 1e-6
    assert abs(abs(camera_yaw_deg(_view(180), HC)) - 180.0) < 1e-6


def test_protocol_uses_only_fit_views_and_names_every_subset() -> None:
    subs = protocol_subsets(CASE)

    assert subs["full"] == ["front", "three_q", "side", "back"]
    assert all("rear_q" not in v for v in subs.values())
    assert subs["loo-front"] == ["three_q", "side", "back"]
    assert subs["loo-back"] == ["front", "three_q", "side"]
    assert {k for k in subs if k.startswith("loo-")} == {"loo-front", "loo-three_q", "loo-side", "loo-back"}


def test_quadrant_and_budget_subsets_follow_the_camera_angles() -> None:
    subs = protocol_subsets(CASE)

    assert subs["no-frontal"] == ["side", "back"]             # both views within 45 degrees of the front are dropped
    assert "no-posterior" not in subs                         # it would equal loo-back, which is already there
    assert subs["n1"] == ["front"]                            # the most frontal view alone
    assert subs["n2"] == ["front", "side"]                    # plus the most lateral one


def test_subsets_that_would_be_empty_or_duplicates_are_left_out() -> None:
    two = {"name": "d", "head_center": HC, "views": {"front": _view(0), "side": _view(-80)}}

    subs = protocol_subsets(two)

    assert subs["full"] == ["front", "side"]
    assert subs["loo-front"] == ["side"] and subs["loo-side"] == ["front"]
    assert "n1" not in subs and "n2" not in subs and "no-frontal" not in subs    # equal to subsets already listed
    assert len({tuple(v) for v in subs.values()}) == len(subs)


def _metrics(per_view_iou: dict[str, float], fit: list[str]) -> dict:
    per_view = {v: {"masks": {"hair_iou": {"num": 0, "den": 0, "value": x}, "skin_false_hair": {"num": 0, "den": 0, "value": 0.01}}} for v, x in per_view_iou.items()}
    return {"fit_views": fit, "per_view": per_view}


def test_protocol_summary_shows_every_view_and_whether_the_fit_saw_it() -> None:
    from moppet.hairbench.protocol import protocol_table

    runs = {
        "full": _metrics({"front": 0.9, "side": 0.8, "rear": 0.6}, ["front", "side"]),
        "loo-side": _metrics({"front": 0.92, "side": 0.5, "rear": 0.55}, ["front"]),
    }

    rows = protocol_table(runs, metric="hair_iou")

    by = {r["subset"]: r for r in rows}
    assert by["full"]["views"] == {"front": (0.9, True), "side": (0.8, True), "rear": (0.6, False)}
    assert by["loo-side"]["views"]["side"] == (0.5, False)
    assert abs(by["full"]["seen_mean"] - 0.85) < 1e-9 and abs(by["full"]["unseen_mean"] - 0.6) < 1e-9
    assert abs(by["loo-side"]["unseen_mean"] - 0.525) < 1e-9 and by["loo-side"]["unseen_worst_view"] == "side"
    assert by["loo-side"]["n_seen"] == 1 and by["loo-side"]["n_unseen"] == 2


def test_leave_one_out_summary_is_the_score_of_each_view_when_it_was_left_out() -> None:
    from moppet.hairbench.protocol import leave_one_out_scores

    runs = {
        "full": _metrics({"front": 0.9, "side": 0.8, "rear": 0.6}, ["front", "side"]),
        "loo-side": _metrics({"front": 0.92, "side": 0.5, "rear": 0.55}, ["front"]),
        "loo-front": _metrics({"front": 0.7, "side": 0.85, "rear": 0.5}, ["side"]),
    }

    loo = leave_one_out_scores(runs, metric="hair_iou")

    assert loo == {"side": {"left_out": 0.5, "seen_in_full": 0.8}, "front": {"left_out": 0.7, "seen_in_full": 0.9}}


def _three_metric_run(values: dict[str, tuple[float, float, float]], fit: list[str]) -> dict:
    return {"fit_views": fit, "per_view": {
        v: {"masks": {"hair_iou": {"value": a}, "skin_false_hair": {"value": b}, "hair_outside_target": {"value": c}}}
        for v, (a, b, c) in values.items()
    }}


def test_the_unseen_view_sentence_names_each_metric_with_its_own_range() -> None:
    from moppet.hairbench.protocol import unseen_ranges, unseen_sentence

    runs = {
        "full": _three_metric_run({"front": (0.9, 0.01, 0.10), "back": (0.8, 0.02, 0.12), "rear": (0.7, 0.60, 0.30)}, ["front", "back"]),
        "loo-back": _three_metric_run({"front": (0.9, 0.01, 0.10), "back": (0.5, 0.04, 0.55), "rear": (0.6, 0.90, 0.20)}, ["front"]),
    }

    assert unseen_ranges(runs, "skin_false_hair") == (0.04, 0.90)
    assert unseen_ranges(runs, "hair_outside_target") == (0.20, 0.55)
    sentence = unseen_sentence(runs)
    assert "false hair on visible skin 4.0–90.0 %" in sentence
    assert "predicted hair outside the reference hair 20.0–55.0 %" in sentence
    assert "hair IoU 0.500–0.700" in sentence
