"""Plan V4 A00: evidence records are rejected when fabricated, stale or out of role."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from moppet.aaa2027.v4 import evidence as ev
from moppet.aaa2027.v4 import ledger as lg
from moppet.aaa2027.v4.criteria import CRITERIA, ROOT, alias_index


@pytest.fixture()
def files(tmp_path: Path):
    subj = tmp_path / "asset.glb"
    subj.write_bytes(b"glb-bytes")
    evaluator = tmp_path / "eval.py"
    evaluator.write_text("print('measure')\n")
    art = tmp_path / "report.json"
    art.write_text("{}")
    return subj, evaluator, art


def _rec(files, cid="G02.skin.self_crossing_pairs_rest", value=0, role="implementation", n=1, **kw):
    """A traced record: the evaluator output (a separate report per value, so the artifact used by
    the shared `art` fixture is left untouched) holds this criterion's value, n and coverage."""
    subj, evaluator, art = files
    kw.setdefault("extra", {"coverage": "full"})
    cov = kw["extra"].get("coverage")
    report = art.with_name(f"criteria_{cid}_{value}_{n}_{cov}.json")
    ident = {"subject_path": subj, "subject_asset": "fixture", "evaluator_path": evaluator, "evaluator_version": "1",
                 "evaluator_deps": kw.pop("evaluator_deps", None)}
    report.write_text(json.dumps({"provenance": ev.provenance(**ident),
                                  "criteria": {cid: {"criterion": cid, "value": value, "n": n, "coverage": cov}}}))
    return ev.make_record(cid, role=role, value=value, n=n, artifacts=[art, report],
                          source={"artifact": str(report), "pointer": f"/criteria/{cid}"}, **ident, **kw)


def test_valid_record_passes_and_fails_by_registry_threshold(files):
    assert ev.check_record(_rec(files, value=0)).outcome == "pass"
    chk = ev.check_record(_rec(files, value=318))
    assert chk.accepted and chk.outcome == "fail"


def test_stale_subject_evaluator_and_artifact_are_rejected(files):
    subj, evaluator, art = files
    r = _rec(files)
    subj.write_bytes(b"changed")
    assert not ev.check_record(r).accepted
    r = _rec(files)
    evaluator.write_text("print('edited')\n")
    assert any("stale evaluator" in x for x in ev.check_record(r).reasons)
    r = _rec(files)
    art.write_text('{"x": 1}')
    assert any("artifact hash" in x for x in ev.check_record(r).reasons)


def test_profile_hash_mismatch_rejected(files):
    r = _rec(files)
    r["profile_sha256"] = "0" * 64
    assert any("profile hash" in x for x in ev.check_record(r).reasons)


def test_fabricated_decision_rejected(files):
    r = _rec(files, value=318, decision="pass")  # claims pass, measurement says fail
    assert not ev.check_record(r).accepted


def test_visual_needs_independent_role(files):
    r = _rec(files, cid="VISUAL.blink_clean", value=None, decision="pass")
    assert not ev.check_record(r).accepted
    q = _rec(files, cid="VISUAL.blink_clean", value=None, role="qa", decision="pass")
    assert ev.check_record(q).accepted


def test_partial_coverage_cannot_pass_but_can_fail(files):
    ok = _rec(files, cid="G09.skin.new_crossing_pairs_vs_rest", value=0, extra={"coverage": "partial"})
    assert not ev.check_record(ok).accepted
    bad = _rec(files, cid="G09.skin.new_crossing_pairs_vs_rest", value=1668, extra={"coverage": "partial"})
    assert ev.check_record(bad).outcome == "fail"


def test_proxy_never_settles_and_unit_must_match(files):
    r = _rec(files, cid="A07.lod.triangle_monotonic_PROXY", value=None, role="qa", decision="pass")
    assert not ev.check_record(r).accepted
    assert ev.disposition([r], "A07.lod.triangle_monotonic_PROXY")["disposition"] == "INSUFFICIENT_EVIDENCE"
    u = _rec(files)
    u["measured"]["unit"] = "mm"
    assert not ev.check_record(u).accepted


def test_disposition_prefers_independent_and_defaults_to_insufficient(files):
    cid = "G02.skin.self_crossing_pairs_rest"
    assert ev.disposition([], cid)["disposition"] == "INSUFFICIENT_EVIDENCE"
    impl = _rec(files, value=0)
    assert ev.disposition([impl], cid)["disposition"] == "SELF_CHECKED_PASS"
    qa = _rec(files, value=318, role="qa")
    assert ev.disposition([impl, qa], cid)["disposition"] == "VERIFIED_FAIL"


def test_thresholds_come_from_frozen_profile_and_aliases_are_unique():
    assert CRITERIA["A04.lid.max_eye_penetration_mm"].threshold() == 0.25
    assert CRITERIA["A07.mem.morph_texture_mib"].threshold() == 256.0
    idx = alias_index()
    assert idx["G09|max new interpenetration tris = 0"] == "G09.skin.new_crossing_pairs_vs_rest"
    assert len(idx) == sum(len(c.aliases) for c in CRITERIA.values())


def test_ledger_roles_and_dependencies(tmp_path: Path):
    p = tmp_path / "ledger.json"
    lg.init(p)
    with pytest.raises(PermissionError):
        lg.set_status("A00", "INDEPENDENT_PASS", role="implementation", by="claude", reason="x", path=p)
    with pytest.raises(PermissionError):
        lg.set_status("A00", "INDEPENDENT_PASS", role="qa", by="codex", reason="x", review="nope.md", path=p)
    with pytest.raises(PermissionError):
        lg.set_status("A00", "CERTIFIED", role="qa", by="codex", reason="x", path=p)
    with pytest.raises(PermissionError):  # A01 depends on A00, which has not reached QA
        lg.set_status("A01", "IN_PROGRESS", role="implementation", by="x", reason="x", path=p)
    lg.set_status("A00", "READY_FOR_INDEPENDENT_QA", role="implementation", by="claude", reason="x", path=p)
    g = lg.set_status("A01", "IN_PROGRESS", role="implementation", by="neon", reason="x", path=p)
    assert g["provisional_on"] == ["A00"]
    assert len(json.loads(p.read_text())["goals"]["A00"]["history"]) == 1


def test_publisher_scan_catches_planted_literal():
    spec = importlib.util.spec_from_file_location("a00_checks", ROOT / "tools" / "v4" / "a00_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.LITERAL.search('            "status": "VISUAL_PASS",')
    assert mod.LITERAL.search("'lifecycle': 'PASSED'}")
    assert not mod.LITERAL.search('"state": "PASSED" if gs["status"] == "VISUAL_PASS" else gs["status"],')
    assert mod.CLAIM.search('"thresholds_match_brief": True,')
    src = (ROOT / "tools" / "publish_next_iteration_reports.py").read_text(encoding="utf-8")
    assert not any(mod.LITERAL.search(line) or mod.CLAIM.search(line) for line in src.splitlines())


def test_changed_metric_library_makes_record_stale(files, tmp_path):
    lib = tmp_path / "metrics.py"
    lib.write_text("def f(): return 1\n")
    r = _rec(files, evaluator_deps=[lib])
    assert ev.check_record(r).accepted
    lib.write_text("def f(): return 2\n")
    assert any("dependency changed" in x for x in ev.check_record(r).reasons)
