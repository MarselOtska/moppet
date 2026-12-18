"""A00 integrity checks that emit evidence records.

    python tools/v4/a00_checks.py

- A00.profile.unchanged: the frozen threshold files still hash to the values recorded at freeze.
- A00.publisher.no_literal_verdicts: no status/lifecycle literal PASS-family assignment and no
  literal threshold-match claim survives in the report publishers.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from moppet.aaa2027.v4.criteria import sha256_file
from moppet.aaa2027.v4.evidence import make_record, provenance

OUT = ROOT / "quality/aaa2027/v4/A00/checks-r3"  # r1, r2 kept as-is (codex a00-r1, a00-r2)
PUBLISHERS = ["tools/publish_next_iteration_reports.py"]
LITERAL = re.compile(r"""["'](status|lifecycle|state)["']\s*:\s*["'](VISUAL_PASS|PASSED|PASS|CERTIFIED|VERIFIED_PASS)["']\s*(,|\}|#|$)""")
# A bare literal assignment only; `"state": "PASSED" if derived == ... else ...` maps an evidence-derived value.
CLAIM = re.compile(r"""thresholds_match_brief["']\s*:\s*True""")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fz = json.loads((ROOT / "quality/aaa2027/v4/A00/freeze_manifest.json").read_text(encoding="utf-8"))
    diffs = {f: {"frozen": h, "now": sha256_file(ROOT / f)} for f, h in fz["frozen_profiles"].items()
             if sha256_file(ROOT / f) != h}
    rep = {"frozen_profiles": fz["frozen_profiles"], "changed": diffs}
    hits = []
    for f in PUBLISHERS:
        for i, line in enumerate((ROOT / f).read_text(encoding="utf-8").splitlines(), 1):
            if LITERAL.search(line) or CLAIM.search(line):
                hits.append({"file": f, "line": i, "text": line.strip()})
    rep["publisher_literal_hits"] = hits
    me = Path(__file__).resolve()
    prof = ROOT / "quality/aaa2027/evaluation-profile.yaml"
    checks = (("A00.profile.unchanged", not diffs, prof, len(fz["frozen_profiles"])),
              ("A00.publisher.no_literal_verdicts", not hits, ROOT / PUBLISHERS[0], len(PUBLISHERS)))
    rep["criteria"] = {cid: {"criterion": cid, "value": bool(val), "n": n, "coverage": "full",
                             "provenance": provenance(subject_path=subj, subject_asset="pipeline", evaluator_path=me,
                                                      evaluator_version="3")}
                       for cid, val, subj, n in checks}
    rp = OUT / "a00_checks.json"
    rp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for cid, val, subj, n in checks:
        r = make_record(cid, role="implementation", subject_path=subj, subject_asset="pipeline",
                        evaluator_path=me, evaluator_version="3", value=bool(val), n=n, artifacts=[rp],
                        extra={"coverage": "full"}, source={"artifact": str(rp), "pointer": f"/criteria/{cid}"})
        (OUT / f"{cid}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({"profiles_changed": list(diffs), "publisher_hits": hits}))
    return 0 if not diffs and not hits else 1


if __name__ == "__main__":
    sys.exit(main())
