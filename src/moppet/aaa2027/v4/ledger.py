"""Plan V4 goal ledger (A00..A12) with role-guarded transitions.

    python -m moppet.aaa2027.v4.ledger status
    python -m moppet.aaa2027.v4.ledger init                     # creates the ledger once
    python -m moppet.aaa2027.v4.ledger set A00 IN_PROGRESS --role implementation --by claude --reason "..."

Rules: an implementation agent never writes INDEPENDENT_PASS, INDEPENDENT_FAIL or CERTIFIED.
INDEPENDENT_* needs role qa and a review file that exists; CERTIFIED needs role panel. A goal may
start while a dependency is only READY_FOR_INDEPENDENT_QA; the ledger records it as provisional.
Every transition is appended to the goal's history; nothing is deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from moppet.aaa2027.v4 import SCHEMA_LEDGER
from moppet.aaa2027.v4.criteria import CRITERIA, ROOT, profile_sha256

LEDGER = ROOT / "quality" / "aaa2027" / "v4" / "goal_ledger.json"
STATUSES = ("NOT_STARTED", "IN_PROGRESS", "IMPLEMENTED", "SELF_CHECKED", "READY_FOR_INDEPENDENT_QA",
            "INDEPENDENT_PASS", "INDEPENDENT_FAIL", "BLOCKED", "CERTIFIED")
IMPL_ALLOWED = {"NOT_STARTED", "IN_PROGRESS", "IMPLEMENTED", "SELF_CHECKED", "READY_FOR_INDEPENDENT_QA", "BLOCKED"}
QA_ALLOWED = {"INDEPENDENT_PASS", "INDEPENDENT_FAIL"}
PANEL_ALLOWED = {"CERTIFIED"}
STARTED_OK = {"READY_FOR_INDEPENDENT_QA", "INDEPENDENT_PASS", "CERTIFIED"}

GOALS: list[tuple[str, str, list[str], list[str], str]] = [
    ("A00", "Truthful gates and frozen evidence", [], ["CB-19", "CB-20"], "QA checkpoint"),
    ("A01", "Cache integrity and reproducible headless builds", ["A00"], ["CB-18"], ""),
    ("A02", "Identity-specific anatomy and production topology", ["A00", "A01"], ["CB-01", "CB-02", "CB-14"], ""),
    ("A03", "Deterministic facial control composition and gaze", ["A02"], ["CB-08"], ""),
    ("A04", "Collision-constrained eyelids and eye assembly", ["A02", "A03"], ["CB-07", "CB-08", "CB-06"], ""),
    ("A05", "Oral anatomy and speech mechanics", ["A02", "A03"], ["CB-11", "CB-12"], "QA checkpoint with A04"),
    ("A06", "Coordinated facial animation and dynamic tissue", ["A04", "A05"], ["CB-12", "CB-13", "CB-14"], ""),
    ("A07", "LOD continuity and resource architecture", ["A06"], ["CB-15", "CB-16", "CB-17"], "QA checkpoint"),
    ("A08", "Photographic skin reconstruction and pigmentation", ["A02", "A07"], ["CB-01", "CB-03", "CB-04"], ""),
    ("A09", "Photorealistic facial fibers", ["A06", "A07", "A08"], ["CB-09", "CB-10", "CB-15"], ""),
    ("A10", "Calibrated skin, eye and hair optics", ["A04", "A08", "A09"], ["CB-05", "CB-06", "CB-20"], ""),
    ("A11", "Integrated runtime and headless production validation", [f"A{i:02d}" for i in range(11)],
     [f"CB-{i:02d}" for i in range(1, 21)], "QA checkpoint"),
    ("A12", "Independent AAA certification", ["A11"], ["CB-19"], "external panel"),
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def load(path: Path = LEDGER) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def init(path: Path = LEDGER) -> dict[str, Any]:
    if path.exists():
        return load(path)
    goals = {}
    for gid, title, deps, issues, qa in GOALS:
        goals[gid] = {"title": title, "status": "NOT_STARTED", "depends_on": deps, "audit_issues": issues,
                      "criteria": sorted(c.id for c in CRITERIA.values() if gid in c.goals),
                      "qa_checkpoint": qa, "provisional_on": [], "evidence_dirs": [], "history": []}
    led = {"schema": SCHEMA_LEDGER, "plan": "MOPPET_PLAN_V4_AUDIT_REMEDIATION.md",
           "audit": "audit/aaa2027", "audited_candidate": "rex_thorbo_ni_v2",
           "profile_sha256_frozen": profile_sha256(), "statuses": list(STATUSES), "goals": goals,
           "experiments": [], "best_known_good": {}, "created_at": _now(), "updated_at": _now()}
    _write_atomic(path, led)
    return led


def set_status(gid: str, status: str, *, role: str, by: str, reason: str, review: str | None = None,
               evidence_dir: str | None = None, path: Path = LEDGER) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status}")
    allowed = {"implementation": IMPL_ALLOWED, "qa": QA_ALLOWED, "panel": PANEL_ALLOWED}.get(role)
    if allowed is None or status not in allowed:
        raise PermissionError(f"role {role!r} may not set {status}")
    if role == "qa" and (not review or not (ROOT / review).is_file()):
        raise PermissionError("an independent disposition needs an existing review file (--review)")
    led = load(path)
    g = led["goals"][gid]
    if status == "IN_PROGRESS" and g["status"] == "NOT_STARTED":
        prov = []
        for d in g["depends_on"]:
            ds = led["goals"][d]["status"]
            if ds not in STARTED_OK:
                raise PermissionError(f"{gid} depends on {d} ({ds}); finish {d} to READY_FOR_INDEPENDENT_QA first")
            if ds != "INDEPENDENT_PASS" and ds != "CERTIFIED":
                prov.append(d)
        g["provisional_on"] = prov
    g["history"].append({"at": _now(), "from": g["status"], "to": status, "role": role, "by": by,
                         "reason": reason, **({"review": review} if review else {})})
    g["status"] = status
    if evidence_dir and evidence_dir not in g["evidence_dirs"]:
        g["evidence_dirs"].append(evidence_dir)
    led["updated_at"] = _now()
    _write_atomic(path, led)
    return g


def add_experiment(goal: str, title: str, outcome: str, detail: str, by: str, path: Path = LEDGER) -> None:
    """Record every experiment, including failed approaches."""
    led = load(path)
    led["experiments"].append({"at": _now(), "goal": goal, "title": title, "outcome": outcome,
                               "detail": detail, "by": by})
    led["updated_at"] = _now()
    _write_atomic(path, led)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="moppet.aaa2027.v4.ledger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    s = sub.add_parser("set")
    s.add_argument("goal")
    s.add_argument("status")
    s.add_argument("--role", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--review")
    s.add_argument("--evidence-dir")
    e = sub.add_parser("experiment")
    e.add_argument("goal")
    e.add_argument("title")
    e.add_argument("outcome")
    e.add_argument("detail")
    e.add_argument("--by", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "init":
        init()
    elif a.cmd == "set":
        set_status(a.goal, a.status, role=a.role, by=a.by, reason=a.reason, review=a.review,
                   evidence_dir=a.evidence_dir)
    elif a.cmd == "experiment":
        add_experiment(a.goal, a.title, a.outcome, a.detail, a.by)
    led = load()
    prof_ok = led["profile_sha256_frozen"] == profile_sha256()
    print(f"profile frozen hash {'OK' if prof_ok else 'CHANGED (all dispositions invalid)'}")
    for gid, g in led["goals"].items():
        prov = f" (provisional on {','.join(g['provisional_on'])})" if g["provisional_on"] else ""
        print(f"{gid} {g['status']:<26} {g['title']}{prov}")
    return 0 if prof_ok else 1


if __name__ == "__main__":
    sys.exit(main())
