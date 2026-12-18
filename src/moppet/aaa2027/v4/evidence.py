"""Evidence records and computed dispositions.

A record is accepted only if every hash it names still matches the file on disk (subject asset,
evaluator source, each artifact), the profile hash equals the current, frozen profile, its unit,
denominator, frame and sample domain are the registry's, and (when it names `measured.source`) its
value, n and coverage equal the evaluator output it points to. A passing value additionally needs
that trace, a positive n, artifacts and explicit full coverage: without them a record can fail a
criterion but never pass it. A record that fails any check is REJECTED with reasons and
contributes nothing. Dispositions:

- ``VERIFIED_PASS`` / ``VERIFIED_FAIL``: from an accepted ``qa`` or ``panel`` record.
- ``SELF_CHECKED_PASS`` / ``SELF_CHECKED_FAIL``: from an accepted ``implementation`` record only.
- ``INSUFFICIENT_EVIDENCE``: no accepted record, or a visual criterion with only implementation
  records, or a proxy criterion (proxies can never settle a gate).

Usage: ``python -m moppet.aaa2027.v4.evidence check <record.json> [...]``
       ``python -m moppet.aaa2027.v4.evidence summarize <dir>``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from moppet.aaa2027.v4 import SCHEMA_EVIDENCE
from moppet.aaa2027.v4.criteria import (
    CRITERIA,
    ROOT,
    Criterion,
    profile_sha256,
    sha256_file,
)

ROLES = ("implementation", "qa", "panel")
REQUIRED = ("schema", "criterion_id", "role", "subject", "evaluator", "profile_sha256", "measured",
            "artifacts", "created_at")


@dataclass
class Check:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    outcome: str | None = None  # "pass" | "fail" | None


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _rel(p: str | Path) -> str:
    q = Path(p).resolve()
    return str(q.relative_to(ROOT)).replace("\\", "/") if q.is_relative_to(ROOT) else str(q)


def provenance(*, subject_path: str | Path, subject_asset: str, evaluator_path: str | Path,
               evaluator_version: str, evaluator_deps: list[str | Path] | None = None) -> dict[str, Any]:
    """What an evaluator writes into its own report (`report["provenance"]`) before any record points
    at it: the subject, evaluator and profile that report was computed from. check_record requires a
    record's subject/evaluator/profile to equal it, so a traced value cannot be re-attributed to a
    different asset or evaluator. make_record builds the same fields from the same arguments."""
    return {
        "subject": {"asset": subject_asset, "path": _rel(subject_path), "sha256": sha256_file(subject_path)},
        "evaluator": {"name": _rel(evaluator_path), "version": str(evaluator_version),
                      "source_sha256": sha256_file(evaluator_path),
                      **({"deps": [{"path": _rel(d), "sha256": sha256_file(d)} for d in evaluator_deps]}
                         if evaluator_deps else {})},
        "profile_sha256": profile_sha256(),
    }


def make_record(criterion_id: str, *, role: str, subject_path: str | Path, subject_asset: str,
                evaluator_path: str | Path, evaluator_version: str, value: Any,
                n: int | None = None, artifacts: list[str | Path] | None = None,
                notes: str = "", decision: str | None = None,
                extra: dict[str, Any] | None = None,
                evaluator_deps: list[str | Path] | None = None,
                source: dict[str, str] | None = None) -> dict[str, Any]:
    """Build a record with hashes taken from disk now. Unit/denominator/frame come from the registry.
    `evaluator_deps`: modules the evaluator computes with (hashed like the evaluator, so a changed
    metric library makes the record stale too). `source`: {"artifact": one of `artifacts`, "pointer":
    JSON pointer to the evaluator's own entry for this criterion ({"criterion", "value", "n",
    "coverage"}) in a report that carries `provenance(...)` of the same arguments}; a record without
    it can fail a criterion but never pass it (check_record)."""
    c = CRITERIA[criterion_id]
    rel = _rel
    prov = provenance(subject_path=subject_path, subject_asset=subject_asset, evaluator_path=evaluator_path,
                      evaluator_version=evaluator_version, evaluator_deps=evaluator_deps)
    rec: dict[str, Any] = {
        "schema": SCHEMA_EVIDENCE,
        "criterion_id": criterion_id,
        "role": role,
        **prov,
        "measured": {"value": value, "unit": c.unit, "denominator": c.denominator, "frame": c.frame,
                     "sample_domain": c.sample_domain, "n": n,
                     **({"source": {"artifact": rel(source["artifact"]), "pointer": source["pointer"]}}
                        if source else {})},
        "artifacts": [{"path": rel(a), "sha256": sha256_file(a)} for a in (artifacts or [])],
        "notes": notes,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if decision is not None:
        rec["decision"] = decision
    if extra:
        rec["extra"] = extra
    return rec


def _json_pointer(doc: Any, pointer: str) -> Any:
    """RFC 6901 JSON pointer lookup; KeyError/IndexError when absent."""
    if pointer in ("", "/"):
        return doc
    for tok in pointer.lstrip("/").split("/"):
        tok = tok.replace("~1", "/").replace("~0", "~")
        doc = doc[int(tok)] if isinstance(doc, list) else doc[tok]
    return doc


def _trace(rec: dict[str, Any], art_ok: set[str]) -> tuple[bool | None, list[str]]:
    """Compare the record's value/n/coverage with the evaluator output it points to.
    Returns (traced, contradictions): traced None when the record names no source."""
    m = rec["measured"]
    src = m.get("source")
    if not src:
        return None, []
    if not isinstance(src, dict):
        return False, [f"measured.source is {type(src).__name__}, not an object"]
    path = str(src.get("artifact", "")).replace("\\", "/")
    if path not in art_ok:
        return False, [f"source artifact {path!r} is not one of the record's verified artifacts"]
    try:
        doc = json.loads(_resolve(path).read_text(encoding="utf-8"))
        entry = _json_pointer(doc, str(src.get("pointer", "")))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        return False, [f"source {path}#{src.get('pointer')} unreadable: {e!r}"]
    if not isinstance(entry, dict) or not {"criterion", "value", "n", "coverage"} <= entry.keys():
        return False, [f"source {path}#{src.get('pointer')} is not a criterion entry (criterion, value, n, coverage)"]
    bad = []
    if entry["criterion"] != rec.get("criterion_id"):
        bad.append(f"evaluator entry is for {entry['criterion']!r}, not {rec.get('criterion_id')!r}")
    if entry["value"] != m.get("value") or type(entry["value"]) is not type(m.get("value")):
        bad.append(f"value {m.get('value')!r} contradicts evaluator output {entry['value']!r}")
    if entry["n"] != m.get("n"):
        bad.append(f"n {m.get('n')!r} contradicts evaluator output {entry['n']!r}")
    cov = (rec.get("extra") or {}).get("coverage")
    if entry["coverage"] != cov:
        bad.append(f"coverage {cov!r} contradicts evaluator output {entry['coverage']!r}")
    # the hashed evaluator output names what it was computed from; the record must claim the same
    prov = entry.get("provenance") or (doc.get("provenance") if isinstance(doc, dict) else None)
    if not isinstance(prov, dict):
        return False, bad + [f"source {path} carries no provenance (subject, evaluator, profile)"]
    for key in ("subject", "evaluator", "profile_sha256"):
        if prov.get(key) != rec.get(key):
            bad.append(f"{key} {rec.get(key)!r} differs from the evaluator output's {prov.get(key)!r}")
    return not bad, bad


def _outcome(c: Criterion, value: Any) -> str | None:
    if c.kind == "visual":
        return None
    thr = c.threshold()
    if c.kind == "true":
        return "pass" if value is True else "fail"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "fail"  # non-numeric or non-finite measurement never passes a numeric gate
    if c.kind == "max":
        return "pass" if value <= thr else "fail"
    if c.kind == "min":
        return "pass" if value >= thr else "fail"
    if c.kind == "eq":
        return "pass" if value == thr else "fail"
    raise ValueError(f"unknown kind {c.kind}")


def check_record(rec: dict[str, Any], *, current_profile_sha: str | None = None) -> Check:
    r: list[str] = []
    for k in REQUIRED:
        if k not in rec:
            r.append(f"missing field {k}")
    if r:
        return Check(False, r)
    if rec["schema"] != SCHEMA_EVIDENCE:
        r.append(f"schema {rec['schema']!r} != {SCHEMA_EVIDENCE}")
    c = CRITERIA.get(rec["criterion_id"])
    if c is None:
        return Check(False, r + [f"unknown criterion {rec['criterion_id']!r}"])
    role = rec["role"]
    if role not in ROLES:
        r.append(f"unknown role {role!r}")
    if c.proxy_for is not None:
        r.append(f"{c.id} is a proxy for {c.proxy_for}; proxies cannot settle a gate")
    prof = current_profile_sha or profile_sha256()
    if rec["profile_sha256"] != prof:
        r.append("profile hash mismatch (record made against a different evaluation profile)")
    # Hash checks: stale or substituted inputs are rejected, never reused.
    sub = rec["subject"]
    sp = _resolve(sub.get("path", ""))
    if not sp.is_file():
        r.append(f"subject missing: {sub.get('path')}")
    elif sha256_file(sp) != sub.get("sha256"):
        r.append(f"subject hash mismatch (stale evidence): {sub.get('path')}")
    ev = rec["evaluator"]
    epath = _resolve(ev.get("name", ""))
    if not epath.is_file():
        r.append(f"evaluator source missing: {ev.get('name')}")
    elif sha256_file(epath) != ev.get("source_sha256"):
        r.append(f"evaluator changed since record (stale evaluator): {ev.get('name')}")
    for d in ev.get("deps", []):
        dp = _resolve(d.get("path", ""))
        if not dp.is_file():
            r.append(f"evaluator dependency missing: {d.get('path')}")
        elif sha256_file(dp) != d.get("sha256"):
            r.append(f"evaluator dependency changed since record (stale evaluator): {d.get('path')}")
    art_ok: set[str] = set()
    for a in rec["artifacts"]:
        ap = _resolve(a.get("path", ""))
        if not ap.is_file():
            r.append(f"artifact missing: {a.get('path')}")
        elif sha256_file(ap) != a.get("sha256"):
            r.append(f"artifact hash mismatch: {a.get('path')}")
        else:
            art_ok.add(str(a.get("path", "")).replace("\\", "/"))
    m = rec["measured"]
    if m.get("unit") != c.unit:
        r.append(f"unit {m.get('unit')!r} != registry unit {c.unit!r}")
    # the record must measure the registered quantity: same denominator, frame and sample domain
    for key in ("denominator", "frame", "sample_domain"):
        if m.get(key) != getattr(c, key):
            r.append(f"{key} {m.get(key)!r} != registry {key} {getattr(c, key)!r}")
    traced, contra = _trace(rec, art_ok)
    r.extend(contra)  # a value that contradicts its own evaluator output is rejected either way
    if c.kind == "visual":
        if role not in ("qa", "panel"):
            r.append("visual criteria accept only qa or panel records")
        dec = rec.get("decision")
        if dec not in ("pass", "fail"):
            r.append("visual record needs decision pass|fail")
        outcome = dec if dec in ("pass", "fail") else None
    else:
        if role not in c.roles:
            r.append(f"role {role} cannot settle {c.id}")
        outcome = _outcome(c, m.get("value"))
        cov = (rec.get("extra") or {}).get("coverage")
        if outcome == "pass":
            # what a pass needs; without it the record can still fail the criterion, never pass it
            if cov != "full":
                r.append(f"coverage {cov!r}: only an explicit 'full' sample of the criterion's domain can pass it")
            n = m.get("n")
            if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
                r.append(f"n {n!r}: a pass needs a positive sample count")
            if not rec["artifacts"]:
                r.append("no artifacts: a pass needs the evaluator output it was read from")
            if traced is not True:
                r.append("value not traced to evaluator output (measured.source): it can fail but never pass")
        if "decision" in rec and rec["decision"] != outcome:
            r.append(f"record claims decision {rec['decision']!r} but the measured value gives {outcome!r}")
    return Check(not r, r, outcome if not r else None)


def disposition(records: list[dict[str, Any]], criterion_id: str, subject_sha256: str | None = None) -> dict[str, Any]:
    """Disposition for one criterion (optionally one subject) from a list of records."""
    c = CRITERIA[criterion_id]
    prof = profile_sha256()
    accepted: list[tuple[dict[str, Any], Check]] = []
    rejected: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("criterion_id") != criterion_id:
            continue
        if subject_sha256 and rec.get("subject", {}).get("sha256") != subject_sha256:
            continue
        chk = check_record(rec, current_profile_sha=prof)
        if chk.accepted:
            accepted.append((rec, chk))
        else:
            rejected.append({"created_at": rec.get("created_at"), "role": rec.get("role"), "reasons": chk.reasons})
    out: dict[str, Any] = {"criterion_id": criterion_id, "origin": c.origin, "threshold": c.threshold(),
                           "kind": c.kind, "accepted": len(accepted), "rejected": rejected}
    if c.proxy_for is not None:
        out["disposition"] = "INSUFFICIENT_EVIDENCE"
        out["why"] = f"proxy for {c.proxy_for}"
        return out
    indep = [(r, k) for r, k in accepted if r["role"] in ("qa", "panel")]
    impl = [(r, k) for r, k in accepted if r["role"] == "implementation"]
    pick = indep or impl
    if not pick:
        out["disposition"] = "INSUFFICIENT_EVIDENCE"
        return out
    latest = max(pick, key=lambda rk: rk[0]["created_at"])
    prefix = "VERIFIED" if indep else "SELF_CHECKED"
    out["disposition"] = f"{prefix}_{latest[1].outcome.upper()}"
    out["value"] = latest[0]["measured"].get("value")
    out["record_created_at"] = latest[0]["created_at"]
    return out


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    recs = []
    for p in paths:
        if p.is_dir():
            recs.extend(json.loads(q.read_text(encoding="utf-8")) for q in sorted(p.rglob("*.json")))
        else:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
    return [r for r in recs if isinstance(r, dict) and r.get("schema") == SCHEMA_EVIDENCE]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="moppet.aaa2027.v4.evidence")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check")
    a.add_argument("records", nargs="+", type=Path)
    b = sub.add_parser("summarize")
    b.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "check":
        bad = 0
        for p in args.records:
            chk = check_record(json.loads(p.read_text(encoding="utf-8")))
            print(json.dumps({"record": str(p), "accepted": chk.accepted, "outcome": chk.outcome, "reasons": chk.reasons}))
            bad += 0 if chk.accepted else 1
        return 1 if bad else 0
    recs = load_records(args.paths)
    ids = sorted({r["criterion_id"] for r in recs if r.get("criterion_id") in CRITERIA})
    for cid in ids:
        subs = sorted({r["subject"]["sha256"] for r in recs if r["criterion_id"] == cid})
        for s in subs:
            d = disposition(recs, cid, s)
            print(json.dumps({**d, "subject_sha256": s[:12]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
