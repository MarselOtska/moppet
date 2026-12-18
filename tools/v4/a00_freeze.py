"""A00 evidence freeze: verify the audited assets are unchanged, fingerprint sources, archive ledgers.

    python tools/v4/a00_freeze.py

Writes `quality/aaa2027/v4/A00/freeze_manifest.json` and copies the historical ledgers into
`quality/aaa2027/v4/history/` (copies, never moves). Fails (exit 1) when an audited asset changed,
because then the audit's evidence no longer describes the file on disk.

Provenance: this working tree has no git revision. The source fingerprint is the SHA-256 over the
sorted list of (relative path, file SHA-256) for every file in SOURCE_GLOBS, so anyone can
recompute it from a copy of the tree.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "audit" / "aaa2027"
Q = ROOT / "quality" / "aaa2027"
OUT = Q / "v4" / "A00"
WB = ROOT.parent / "Workbench" / "plugins" / "moppet" / "web"

SOURCE_GLOBS = ["src/moppet/**/*.py", "blender/**/*.py", "web/**/*.js", "tools/**/*.py", "tools/**/*.mjs",
                "rust/**/*.rs", "pyproject.toml"]
FROZEN = ["quality/aaa2027/evaluation-profile.yaml", "eval/thresholds.yaml",
          "quality/next-iteration/evaluation-profile.json"]
LEDGERS = ["quality/aaa2027/state.json", "quality/aaa2027/remediation_state.json",
           "quality/aaa2027/roadmap.md", "plan.md", "quality/next-iteration/state.json"]
FAMILIES = {"rex_thorbo_aaa2027": "AAA2027 (historical)", "rex_thorbo_r2027": "R2027 (likeness comparator only)",
            "rex_thorbo_ni_v1": "NI v1 (historical)", "rex_thorbo_ni_v2": "NI v2 (audited; negative regression fixture)"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p.resolve())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    am = json.loads((AUDIT / "ASSET_MANIFEST.json").read_text(encoding="utf-8"))
    verified, changed, missing = 0, [], []
    for k, (size, digest) in am["files"].items():
        p = ROOT / k.replace("\\", "/")
        if not p.is_file():
            missing.append(k)
        elif p.stat().st_size != size or sha(p) != digest:
            changed.append({"path": k, "audit_sha256": digest, "now_sha256": sha(p)})
        else:
            verified += 1
    src = []
    for g in SOURCE_GLOBS:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                src.append((rel(p), sha(p)))
    wb = [(rel(p), sha(p)) for p in sorted(WB.glob("*.js"))] if WB.is_dir() else []
    fp = hashlib.sha256("\n".join(f"{a} {b}" for a, b in sorted(set(src))).encode()).hexdigest()
    families = {}
    for fam, role in FAMILIES.items():
        d = Q / "golden-assets" / fam
        families[fam] = {"role": role, "files": {rel(p): sha(p) for p in sorted(d.rglob("*")) if p.is_file()
                                                 and p.suffix in (".glb", ".blend", ".json", ".png")}}
    hist = Q / "v4" / "history"
    hist.mkdir(parents=True, exist_ok=True)
    archived = {}
    for f in LEDGERS:
        p = ROOT / f
        if p.is_file():
            dst = hist / (f.replace("/", "__") + ".pre_v4")
            if not dst.exists():  # first freeze wins; never overwrite the archived copy
                shutil.copyfile(p, dst)
            archived[f] = {"sha256_now": sha(p), "archive": rel(dst), "archive_sha256": sha(dst)}
    man = {
        "schema": "moppet.v4.freeze/1",
        "created_at": now,
        "revision": "no git revision in this working tree; provenance is the content fingerprint below",
        "source_fingerprint": {"sha256": fp, "files": len(src), "globs": SOURCE_GLOBS,
                               "recipe": "sha256 over sorted 'relpath sha256' lines"},
        "workbench_moppet_web": dict(wb),
        "frozen_profiles": {f: sha(ROOT / f) for f in FROZEN if (ROOT / f).is_file()},
        "audit_manifest_check": {"verified": verified, "changed": changed, "missing": missing,
                                 "audit_pipeline_fingerprint": am.get("pipeline")},
        "families": families,
        "archived_ledgers": archived,
        "canonical_scene": "quality/aaa2027/v4/A00/canonical_scene.json",
    }
    (OUT / "freeze_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({"verified": verified, "changed": len(changed), "missing": len(missing),
                      "source_fingerprint": fp, "files": len(src)}))
    for c in changed[:20]:
        print("CHANGED", c["path"])
    for m in missing[:20]:
        print("MISSING", m)
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
