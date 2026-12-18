# Autonomous Digital Human Pipeline — 2027 AAA Fidelity Roadmap (Workspace Record)

- **Roadmap Version:** `1.0`
- **Target Scope:** `AAA2027_HEAD_NO_SCALP_HAIR` (head + neck hero digital human; brows, eyelashes, and facial vellus hair included; scalp hair and full-body certification excluded unless explicitly enabled via `EXT01`).
- **Operating Mode:** Headless, autonomous, resumable, test-driven, commercial-safe open-weight/open-source/first-party only.
- **Live Browser Showcase:** Directed Workbench (`http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1`) powered by Three.js r187 WebGPU + TSL + `directed-lighting`.

## Goal Dependency Sequence
| Goal | Workstream | Primary Dependency |
|---|---|---|
| `G00` | Repository audit, baseline and evaluation harness | None |
| `G01` | Input normalization, identity and multi-view consistency | `G00` |
| `G02` | Reconstruction and anatomical master geometry | `G01` |
| `G03` | Production topology, UVs and baking | `G02` |
| `G04` | Relightable base textures and material maps | `G03` |
| `G05` | Physically based skin shader | `G04` |
| `G06` | Eyes, eyelids, tear film and lashes | `G05` |
| `G07` | Lips, mouth, teeth, tongue and oral cavity | `G06` |
| `G08` | Tertiary detail, eyebrows and vellus hair | `G07` |
| `G09` | Facial and neck rig / deformation | `G08` |
| `G10` | Dynamic wrinkle and material deformation | `G09` |
| `G11` | Runtime renderer integration | `G10` |
| `G12` | LODs, compression and resource optimization | `G11` |
| `G13` | Headless automation, model routing and resilience | `G12` |
| `G14` | Blind evaluation and automated regression validation | `G13` |
| `G15` | Release certification and final fidelity gate | `G14` |

## CLI Orchestrator Entrypoints
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 status
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 audit
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 run --input <refs_dir> --job-id <job_id>
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 resume --job-id <job_id>
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 validate --job-id <job_id>
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 render <asset.blend> --out <dir> --expressions
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 benchmark --asset <hero_lod0.glb> --profile desktop-1440p60
.\.venv\Scripts\python.exe -m moppet.cli aaa2027 certify --release candidate-001
```

## Persistent State & Artifacts
- State machine: `state.json`
- Frozen evaluation profile: `evaluation-profile.yaml`
- Asset contract schema: `asset-schema.json`
- Frozen dataset splits (50 CC0 GT + 3 real packs): `dataset-manifest.json`
- Model & license registries: `model-registry.json`, `license-manifest.json`
- Goal reports: `reports/G00/report.{json,md}` .. `reports/G15/report.{json,md}`
- Failure/regression audit trail: `failures/`
- Release manifest contract: `release-manifests/candidate-001.json`

## Plan V4 amendment (2026-12-12): audit-driven recovery, A00-A12

The Codex audit (`audit/aaa2027/`, 3.96/10, release rejected) supersedes the execution order above wherever they conflict. G00-G13 were reopened (status `REGRESSION` with a `reopened_v4` record naming the CB issues); thresholds are unchanged. Plan: `MOPPET_PLAN_V4_AUDIT_REMEDIATION.md`.

- Ledger (A00-A12, role-guarded statuses): `quality/aaa2027/v4/goal_ledger.json`; `python -m moppet.aaa2027.v4.ledger status`
- Criteria (canonical IDs, units, denominators, profile-sourced thresholds): `src/moppet/aaa2027/v4/criteria.py`
- Evidence and computed dispositions: `python -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4`
- A00 freeze / replay / checks: `tools/v4/a00_freeze.py`, `tools/v4/a00_replay.py <asset>`, `tools/v4/a00_checks.py`; runtime fixtures `tools/v4/runtime/*.mjs`
- Canonical validation scene: `quality/aaa2027/v4/A00/canonical_scene.json`
- Pre-V4 ledgers (history, never edited): `quality/aaa2027/v4/history/`
- QA: Codex (independent); external panel for A12. Implementation agents never write INDEPENDENT_PASS or CERTIFIED.
