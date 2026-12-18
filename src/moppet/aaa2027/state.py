"""Persistent atomic state machine and structured goal reporting for AAA 2027 Digital Human Roadmap."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

GoalStatus = Literal["PENDING", "IN_PROGRESS", "VALIDATING", "PASSED", "FAILED", "BLOCKED", "REGRESSION"]

GOAL_ORDER: tuple[str, ...] = tuple(f"G{i:02d}" for i in range(16))

GOAL_TITLES: dict[str, str] = {
    "G00": "Repository audit, baseline and evaluation harness",
    "G01": "Input normalization, identity and multi-view consistency",
    "G02": "Reconstruction and anatomical master geometry",
    "G03": "Production topology, UVs and baking",
    "G04": "Relightable base textures and material maps",
    "G05": "Physically based skin shader",
    "G06": "Eyes, eyelids, tear film and lashes",
    "G07": "Lips, mouth, teeth, tongue and oral cavity",
    "G08": "Tertiary detail, eyebrows and vellus hair",
    "G09": "Facial and neck rig / deformation",
    "G10": "Dynamic wrinkle and material deformation",
    "G11": "Runtime renderer integration",
    "G12": "LODs, compression and resource optimization",
    "G13": "Headless automation, model routing and resilience",
    "G14": "Blind evaluation and automated regression validation",
    "G15": "Release certification and final fidelity gate",
}

GOAL_DEPS: dict[str, list[str]] = {
    "G00": [],
    **{f"G{i:02d}": [f"G{i - 1:02d}"] for i in range(1, 16)},
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def quality_root(base: Path | None = None) -> Path:
    return (base or repo_root()) / "quality" / "aaa2027"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pipeline_fingerprint(root: Path | None = None) -> str:
    """Compute a deterministic SHA-256 fingerprint across first-party source, blender scripts, and web shaders."""
    base = (root or repo_root()).resolve()
    h = hashlib.sha256()
    scan_dirs = [
        base / "src" / "moppet",
        base / "blender",
        base / "web",
        base / "rust" / "moppet_core" / "src",
        base / "eval",
    ]
    files: list[Path] = []
    for d in scan_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if any(part in ("__pycache__", "synthetic", "synthetic_gt", "target") for part in p.parts):
                continue
            if p.suffix.lower() in (".py", ".js", ".mjs", ".rs", ".toml", ".yaml", ".json", ".cu", ".html", ".css"):
                files.append(p)
    for f in sorted(files):
        rel = f.relative_to(base).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(f).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


class GoalRecord(BaseModel):
    status: GoalStatus = "PENDING"
    attempts: int = 0
    max_attempts: int = 3
    started_at: str | None = None
    updated_at: str | None = None
    passed_at: str | None = None
    fingerprint: str | None = None
    blocker: str | None = None
    evidence: list[str] = Field(default_factory=list)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


class RoadmapState(BaseModel):
    roadmap_version: str = "1.0"
    target: str = "AAA2027_HEAD_NO_SCALP_HAIR"
    active_goal: str = "G00"
    goals: dict[str, GoalRecord] = Field(
        default_factory=lambda: {g: GoalRecord() for g in GOAL_ORDER}
    )
    evaluation_profile_hash: str | None = None
    dataset_manifest_hash: str | None = None
    model_registry_hash: str | None = None
    last_passing_revision: str | None = None
    blockers: list[dict[str, Any]] = Field(default_factory=list)
    approved_resource_budget: dict[str, Any] = Field(
        default_factory=lambda: {
            "max_hypotheses_per_goal": 3,
            "gpu": "NVIDIA GeForce RTX 4090 (24564 MiB)",
            "vram_cap_mb": 20480,
            "external_paid_api_budget_usd": 0.0,
        }
    )
    updated_at: str = Field(default_factory=utc_now_iso)


def ensure_workspace_dirs(qroot: Path | None = None) -> Path:
    qr = qroot or quality_root()
    for sub in [
        "baselines",
        "renders",
        "metrics",
        "failures",
        "golden-assets",
        "release-manifests",
        "datasets",
        *(f"reports/{g}" for g in GOAL_ORDER),
    ]:
        (qr / sub).mkdir(parents=True, exist_ok=True)
    return qr


def save_state_atomic(state: RoadmapState, qroot: Path | None = None) -> Path:
    qr = ensure_workspace_dirs(qroot)
    state.updated_at = utc_now_iso()
    target = qr / "state.json"
    data = state.model_dump_json(indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".state_", suffix=".tmp", dir=str(qr))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def load_state(qroot: Path | None = None) -> RoadmapState:
    qr = ensure_workspace_dirs(qroot)
    target = qr / "state.json"
    if not target.exists():
        st = RoadmapState()
        save_state_atomic(st, qr)
        return st
    raw = json.loads(target.read_text(encoding="utf-8"))
    st = RoadmapState.model_validate(raw)
    for g in GOAL_ORDER:
        if g not in st.goals:
            st.goals[g] = GoalRecord()
    return st


def prerequisites_pass(state: RoadmapState, goal_id: str) -> bool:
    return all(state.goals[dep].status == "PASSED" for dep in GOAL_DEPS.get(goal_id, []))


def earliest_incomplete_goal(state: RoadmapState) -> str | None:
    for g in GOAL_ORDER:
        if state.goals[g].status != "PASSED":
            return g
    return None


def invalidate_goal_and_dependents(state: RoadmapState, goal_id: str, reason: str) -> list[str]:
    affected: list[str] = []
    idx = GOAL_ORDER.index(goal_id)
    for g in GOAL_ORDER[idx:]:
        rec = state.goals[g]
        if rec.status == "PASSED" or g == goal_id:
            rec.status = "REGRESSION" if g == goal_id else "PENDING"
            rec.updated_at = utc_now_iso()
            rec.blocker = reason if g == goal_id else None
            affected.append(g)
    state.active_goal = goal_id
    return affected


def update_goal_status(
    state: RoadmapState,
    goal_id: str,
    status: GoalStatus,
    *,
    evidence: list[str] | None = None,
    summary_metrics: dict[str, Any] | None = None,
    blocker: str | None = None,
    fingerprint: str | None = None,
    increment_attempt: bool = False,
) -> RoadmapState:
    rec = state.goals[goal_id]
    now = utc_now_iso()
    if status == "IN_PROGRESS":
        if rec.started_at is None:
            rec.started_at = now
        if increment_attempt:
            rec.attempts += 1
        rec.blocker = None
    elif status == "PASSED":
        rec.passed_at = now
        rec.blocker = None
        if fingerprint:
            rec.fingerprint = fingerprint
            state.last_passing_revision = fingerprint
    elif status == "BLOCKED":
        rec.blocker = blocker or "Unspecified blocker"
        state.blockers = [b for b in state.blockers if b.get("goal") != goal_id] + [
            {"goal": goal_id, "reason": rec.blocker, "timestamp": now}
        ]
    rec.status = status
    rec.updated_at = now
    if evidence is not None:
        rec.evidence = list(dict.fromkeys(evidence))
    if summary_metrics is not None:
        rec.summary_metrics = summary_metrics
    nxt = earliest_incomplete_goal(state)
    state.active_goal = nxt or "G15"
    return state


def write_goal_report(
    goal_id: str,
    *,
    status: GoalStatus,
    hypothesis: str,
    revisions: dict[str, Any],
    commands: list[str],
    data_split: dict[str, Any],
    metrics_before: dict[str, Any],
    metrics_after: dict[str, Any],
    visual_evidence: list[str],
    failed_cases: list[dict[str, Any]],
    timings_s: dict[str, float],
    peak_memory_mb: dict[str, float],
    known_limitations: list[str],
    licenses_affected: list[str],
    next_action: str,
    exit_gate: dict[str, bool],
    qroot: Path | None = None,
) -> tuple[Path, Path]:
    """Write both machine-readable report.json and human-readable report.md for a goal."""
    qr = ensure_workspace_dirs(qroot)
    rdir = qr / "reports" / goal_id
    rdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "goal_id": goal_id,
        "title": GOAL_TITLES.get(goal_id, goal_id),
        "status": status,
        "generated_at": utc_now_iso(),
        "hypothesis": hypothesis,
        "revisions": revisions,
        "commands_executed": commands,
        "data_split": data_split,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "visual_evidence_paths": visual_evidence,
        "failed_cases": failed_cases,
        "timings_s": timings_s,
        "peak_memory_mb": peak_memory_mb,
        "known_limitations": known_limitations,
        "licenses_affected": licenses_affected,
        "exit_gate": exit_gate,
        "next_action": next_action,
    }
    json_path = rdir / "report.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    lines = [
        f"# {goal_id} — {payload['title']}",
        "",
        f"- **Status:** `{status}`",
        f"- **Generated:** `{payload['generated_at']}`",
        f"- **Pipeline Fingerprint:** `{revisions.get('pipeline_fingerprint', 'unknown')}`",
        "",
        "## Hypothesis",
        hypothesis,
        "",
        "## Exit Gate",
    ]
    for k, ok in exit_gate.items():
        lines.append(f"- [{'x' if ok else ' '}] {k}")
    lines.extend([
        "",
        "## Commands Executed",
        "```powershell",
        *commands,
        "```",
        "",
        "## Data Split & Sample Counts",
        "```json",
        json.dumps(data_split, indent=2),
        "```",
        "",
        "## Metrics (Before vs After)",
        "### Before",
        "```json",
        json.dumps(metrics_before, indent=2, default=str),
        "```",
        "### After",
        "```json",
        json.dumps(metrics_after, indent=2, default=str),
        "```",
        "",
        "## Visual Evidence",
        *([f"- `{p}`" for p in visual_evidence] or ["- None"]),
        "",
        "## Failed Cases",
        *(
            [f"- `{json.dumps(fc, default=str)}`" for fc in failed_cases]
            if failed_cases
            else ["- None"]
        ),
        "",
        "## Timings & Peak Memory",
        f"- Timings (s): `{json.dumps(timings_s)}`",
        f"- Peak Memory (MiB): `{json.dumps(peak_memory_mb)}`",
        "",
        "## Known Limitations",
        *([f"- {x}" for x in known_limitations] or ["- None"]),
        "",
        "## Licenses Affected",
        *([f"- {x}" for x in licenses_affected] or ["- None"]),
        "",
        "## Next Action",
        next_action,
        "",
    ])
    md_path = rdir / "report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
