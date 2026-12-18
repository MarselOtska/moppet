"""A00: reopen historical passes that the audit showed were unsupported. Idempotent.

    python tools/v4/a00_reopen.py

- quality/aaa2027/state.json: G00..G13 PASSED -> REGRESSION (the state machine's own vocabulary),
  with a `reopened_v4` record naming the audit issues; G14/G15 stay BLOCKED with a corrected reason.
- quality/aaa2027/remediation_state.json: R00..R08 PASSED -> REOPENED_V4.
- quality/next-iteration/state.json (read by the Studio dashboard): R*.1 VISUAL_PASS -> REOPENED_V4.
The pre-V4 files were archived by tools/v4/a00_freeze.py; run that first (this script refuses otherwise).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "quality/aaa2027/v4/history"
NOW = datetime.now(UTC).isoformat(timespec="seconds")
WHY = "Plan V4 A00: Codex audit 2026-12-12 (audit/aaa2027/ACCEPTANCE_GATE_AUDIT.md) found this pass unsupported or failed"
G_ISSUES = {
    "G00": ["CB-19", "CB-20"], "G01": ["CB-01"], "G02": ["CB-02", "CB-07"], "G03": ["CB-02"], "G04": ["CB-03"],
    "G05": ["CB-05"], "G06": ["CB-06", "CB-07", "CB-08"], "G07": ["CB-11"], "G08": ["CB-04", "CB-09", "CB-10"],
    "G09": ["CB-07", "CB-12"], "G10": ["CB-13"], "G11": ["CB-08"], "G12": ["CB-15", "CB-16", "CB-17"],
    "G13": ["CB-18"], "G14": ["CB-19"], "G15": ["CB-19"],
}


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _save(p: Path, d: dict) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def main() -> int:
    need = ["quality__aaa2027__state.json.pre_v4", "quality__aaa2027__remediation_state.json.pre_v4",
            "quality__next-iteration__state.json.pre_v4"]
    if not all((HIST / n).is_file() for n in need):
        print("refusing: archive missing; run tools/v4/a00_freeze.py first")
        return 1
    changed = []
    p = ROOT / "quality/aaa2027/state.json"
    s = _load(p)
    for gid, g in s["goals"].items():
        if g.get("status") == "PASSED":
            g["reopened_v4"] = {"at": NOW, "previous_status": "PASSED", "issues": G_ISSUES.get(gid, []), "reason": WHY}
            g["status"] = "REGRESSION"
            changed.append(gid)
    for b in s.get("blockers", []):
        if b.get("goal") in ("G14", "G15") and not b.get("reopened_v4"):
            b["superseded_reason"] = b.get("reason")
            b["reason"] = ("BLOCKED: G00-G13 reopened by Plan V4 A00 (audit 3.96/10, 42 verified failures); "
                           "the earlier 'all R00-R08 remediated' claim is unsupported. External panel also required.")
            b["reopened_v4"] = NOW
    s["active_goal"] = "G00"
    s["v4_ledger"] = "quality/aaa2027/v4/goal_ledger.json"
    s["updated_at"] = NOW
    _save(p, s)
    p = ROOT / "quality/aaa2027/remediation_state.json"
    r = _load(p)
    for gid, g in r["goals"].items():
        if g.get("status") == "PASSED":
            g.update({"status": "REOPENED_V4", "previous_status": "PASSED", "reopened_at": NOW})
            changed.append(gid)
    if not r.get("superseded_disposition"):
        r["superseded_disposition"] = r.get("disposition_current")
    r["disposition_current"] = "REOPENED_V4 - see quality/aaa2027/v4/goal_ledger.json (Plan V4)"
    r["updated_at"] = NOW
    _save(p, r)
    p = ROOT / "quality/next-iteration/state.json"
    n = _load(p)
    for gid, g in n["goals"].items():
        if g.get("status") == "VISUAL_PASS" or g.get("state") == "PASSED":
            g["historical_claim"] = g.get("status")
            g.update({"status": "REOPENED_V4", "state": "REOPENED_V4", "lifecycle": "REOPENED_V4", "reopened_at": NOW,
                      "reopen_reason": WHY})
            changed.append(gid)
    n["status"] = "REOPENED_V4"
    n["v4_ledger"] = "quality/aaa2027/v4/goal_ledger.json"
    n["updated_at"] = NOW
    _save(p, n)
    print(json.dumps({"reopened": changed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
