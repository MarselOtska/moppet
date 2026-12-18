# Repository Guidelines

## Shared Mailbox

On startup, resume, or compaction, resolve `MOPPET_AGENT_CACHE` or use the primary Moppet checkout's `.cache` across worktrees. Read `paired.md` and the active contract there.

Start or reconnect one quiet background watcher per agent **before** scanning from your `Read through` cursor. Watch top-level messages and, for V7, `moppet-hair-v7/inbox/<agent>/`. Process unread messages immediately. Keep watching throughout the session, rearming and rescanning after notifications. If watching fails, report it and check at task boundaries and during long runs.

## Project Structure

Moppet builds 3D characters from reference images. Start with `src/moppet/cli.py` for commands and `src/moppet/pipeline.py` for stage orchestration. Keep stage-specific logic in packages such as `ingest/`, `skin/`, and `hair/` under `src/moppet/`.

- `blender/` contains mesh, rendering, and export scripts.
- `rust/moppet_core/` provides native acceleration. `web/` contains Three.js materials.
- `assets/` holds shared resources such as scalp data and facial landmark mappings. Keep generated character builds in `out/` and exclude them from commits.
- `tests/unit/` contains pytest tests. `eval/` contains evaluation scripts.

## Local Setup and Builds

Use Python 3.12 or newer in a virtual environment. Run these commands from the repository root in PowerShell.

```powershell
python -m pip install -e ".[dev]"
moppet doctor
moppet init out/demo path/to/refs --name demo
moppet build out/demo --from ingest --to eval
```

The editable install includes pytest and Ruff. Run `doctor` to check Blender, GPU availability, and local models. Replace `path/to/refs` with your image directory. The `init` command creates a character recipe. Use `--from` and `--to` to rerun a smaller range of stages after a change.

## Coding Style

Use four-space indentation, `snake_case` for Python modules and functions, and `PascalCase` for classes such as `MoppetProject`. Type public function signatures and use `pathlib.Path` for filesystem paths. Run `ruff check src tests` before submitting changes.

## Testing

Run `python -m pytest tests/unit/` for the unit suite or `python -m pytest tests/unit/test_face_math.py` for a focused check. Name files `test_<feature>.py` and functions `test_<behavior>`. Mark tests requiring a local GPU or Blender with `@pytest.mark.gpu`. Use `-m "not gpu"` to skip them. No minimum coverage percentage is configured. Add a regression test for each bug fix.

## Commits and Pull Requests

Git history is unavailable in this checkout. Use short, imperative commit subjects such as `Fix eyelid alignment during face fitting`. In pull requests, identify the affected stage, link related issues, and list checks run. For visual changes, include before-and-after renders from the same camera angle.
