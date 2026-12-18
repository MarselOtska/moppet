"""A00 evidence integrity: codex probe set (a00-r1) as regression tests, plus positive controls."""

from __future__ import annotations

import copy
import json

import pytest

from moppet.aaa2027.v4 import evidence as ev

CID = "G02.skin.self_crossing_pairs_rest"  # max 0 triangle pairs


@pytest.fixture()
def made(tmp_path):
    subj = tmp_path / "hero_lod0.glb"
    subj.write_bytes(b"glb")
    evaluator = tmp_path / "replay.py"
    evaluator.write_text("# evaluator\n")

    dep = tmp_path / "metrics.py"
    dep.write_text("# metric library\n")

    def build(value, n=48354, coverage="full", entry=None, subject=subj, asset="fixture"):
        report = tmp_path / f"report_{asset}_{value}_{n}_{coverage}.json"
        kw = {"subject_path": subject, "subject_asset": asset, "evaluator_path": evaluator, "evaluator_version": "t",
                  "evaluator_deps": [dep]}
        report.write_text(json.dumps({"provenance": ev.provenance(**kw), "criteria": {
            CID: entry or {"criterion": CID, "value": value, "n": n, "coverage": coverage}}}))
        return ev.make_record(CID, role="implementation", value=value, n=n, artifacts=[report],
                              extra={"coverage": coverage},
                              source={"artifact": str(report), "pointer": f"/criteria/{CID}"}, **kw)
    build.tmp = tmp_path
    return build


def disp(rec):
    return ev.disposition([rec], CID, rec["subject"]["sha256"])["disposition"]


def test_traced_values_settle_both_ways(made):
    assert disp(made(318)) == "SELF_CHECKED_FAIL"
    assert disp(made(0)) == "SELF_CHECKED_PASS"  # positive control: traced, full, n >= 1


@pytest.mark.parametrize("scenario", ["zero_with_contradictory_report", "fail_with_passing_report", "empty_artifacts",
                                      "wrong_denominator", "wrong_domain", "wrong_frame", "n_zero", "n_missing",
                                      "coverage_removed", "coverage_partial", "source_removed", "source_not_artifact",
                                      "bool_for_int"])
def test_mutations_never_pass(made, scenario):
    if scenario == "fail_with_passing_report":
        rec = made(0)
        rec["measured"]["value"] = 318  # pass -> fail direction: still a contradiction, rejected
    else:
        rec = copy.deepcopy(made(318))
        m = rec["measured"]
        m["value"] = 0
        if scenario == "wrong_denominator":
            m["denominator"] = "one cherry-picked triangle"
        if scenario == "wrong_domain":
            m["sample_domain"] = "nothing sampled"
        if scenario == "wrong_frame":
            m["frame"] = "undefined screen units"
        if scenario == "n_zero":
            m["n"] = 0
        if scenario == "n_missing":
            m["n"] = None
        if scenario == "empty_artifacts":
            rec["artifacts"] = []
        if scenario == "coverage_removed":
            rec.pop("extra")
        if scenario == "coverage_partial":
            rec["extra"]["coverage"] = "partial"
        if scenario == "source_removed":
            m.pop("source")
        if scenario == "source_not_artifact":
            m["source"]["artifact"] = "somewhere/else.json"
        if scenario == "bool_for_int":
            m["value"] = False
    chk = ev.check_record(rec)
    assert chk.outcome != "pass"
    assert disp(rec) != "SELF_CHECKED_PASS"


def test_untraced_failure_is_preserved(made):
    """An older record without a source still records a failure (it can fail, never pass)."""
    rec = made(318)
    rec["measured"].pop("source")
    assert disp(rec) == "SELF_CHECKED_FAIL"


def test_value_cannot_be_reattributed_to_another_subject_or_evaluator(made):
    """codex a00-r2: a clean asset's traced record with another asset's subject (or evaluator) must not pass."""
    other = made.tmp / "other_lod0.glb"
    other.write_bytes(b"other glb")
    failing = made(318, subject=other, asset="other")  # the other asset really has 318 pairs
    clean = made(0)
    unrelated = made.tmp / "mesh_io.py"
    unrelated.write_text("# unrelated module\n")
    attacks = {
        "subject_swapped": lambda r: r.__setitem__("subject", copy.deepcopy(failing["subject"])),
        "path_digest_swapped_name_kept": lambda r: r["subject"].update(path=failing["subject"]["path"],
                                                                       sha256=failing["subject"]["sha256"]),
        "evaluator_swapped": lambda r: r["evaluator"].update(name=str(unrelated), source_sha256=ev.sha256_file(unrelated)),
        "deps_dropped": lambda r: r["evaluator"].pop("deps"),
        "version_changed": lambda r: r["evaluator"].update(version="u"),
        "source_is_string": lambda r: r["measured"].__setitem__("source", "report.json#/criteria"),
    }
    for name, attack in attacks.items():
        rec = copy.deepcopy(clean)
        attack(rec)
        assert disp(rec) != "SELF_CHECKED_PASS", name
        assert ev.check_record(rec).outcome != "pass", name
    assert disp(failing) == "SELF_CHECKED_FAIL"
    assert disp(clean) == "SELF_CHECKED_PASS"


def test_entry_for_another_criterion_is_rejected(made):
    rec = made(0, entry={"criterion": "A05.oral.parts_labelled", "value": 0, "n": 48354, "coverage": "full"})
    assert not ev.check_record(rec).accepted
