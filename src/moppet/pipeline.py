"""High-level MoppetProject orchestrator: deterministic cached stages, semantic refinements, and builds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from moppet.base.landmark_map import build_base_landmark_map
from moppet.base.manifest import DEFAULT_REGISTRY
import moppet.base.mpfb2_hd_adapter  # noqa: F401  (registers mpfb2_hd_v1)
import moppet.base.vitruvian_cc0_adapter  # noqa: F401  (registers vitruvian_cc0_v1)
from moppet.core.paths import find_mediapipe_face_model
from moppet.eval.score import run_evaluation
from moppet.schema import (
    BaseTopologyManifest,
    CharacterRecipe,
    EvalMetrics,
    IngestAudit,
    load_json,
    save_json,
)
from moppet.stages.bake_skin_pbr import run_bake_skin_pbr
from moppet.stages.hair_fit import run_hair_stage
from moppet.stages.ingest import run_ingest
from moppet.stages.refine_face import run_fit_face

STAGES = ("ingest", "base", "fit_face", "skin", "hair", "eval")

# Two face-fit pipes, kept side by side until final renders decide the default (README "Pipes").
#   standard:      historical behaviour; the CUDA fit is unseeded, so rebuilds differ by up to ~2.6 mm.
#   deterministic: seeded fit with torch deterministic algorithms; rebuilds are geometry-identical.
PIPES = ("standard", "deterministic")


def set_fit_pipe(pipe: str) -> None:
    """Select the face-fit pipe for this process (read by refine_face via the environment)."""
    import os

    if pipe not in PIPES:
        raise ValueError(f"pipe must be one of {PIPES}")
    if pipe == "deterministic":
        os.environ["MOPPET_DETERMINISTIC"] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        os.environ.pop("MOPPET_DETERMINISTIC", None)


class MoppetProject:
    """Manages a character build directory with deterministic stage caching and semantic refinement."""

    def __init__(self, project_dir: str | Path) -> None:
        self.root = Path(project_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.recipe_path = self.root / "recipe.json"

    @property
    def ingest_dir(self) -> Path:
        return self.root / "00_ingest"

    @property
    def base_dir(self) -> Path:
        return self.root / "01_base"

    @property
    def face_dir(self) -> Path:
        return self.root / "02_face"

    @property
    def skin_dir(self) -> Path:
        return self.root / "03_skin"

    @property
    def hair_dir(self) -> Path:
        return self.root / "04_hair"

    @property
    def eval_dir(self) -> Path:
        return self.root / "05_eval"

    def init_recipe(self, refs_dir: str | Path, name: str = "character", **overrides: Any) -> CharacterRecipe:
        recipe = CharacterRecipe(name=name, refs_dir=str(Path(refs_dir).resolve()))
        recipe.base.name = name
        for section, vals in overrides.items():
            if hasattr(recipe, section) and isinstance(vals, dict):
                sub = getattr(recipe, section)
                unknown = set(vals.keys()) - set(type(sub).model_fields.keys())
                if unknown:
                    raise ValueError(f"Unknown field(s) for recipe.{section}: {sorted(unknown)}")
                updated = type(sub).model_validate({**sub.model_dump(), **vals})
                setattr(recipe, section, updated)
        save_json(recipe, self.recipe_path)
        return recipe

    def load_recipe(self) -> CharacterRecipe:
        if not self.recipe_path.exists():
            raise FileNotFoundError(f"No recipe.json in {self.root}. Run `moppet init` first.")
        return load_json(CharacterRecipe, self.recipe_path)

    def patch_recipe(self, section: str, updates: dict[str, Any]) -> CharacterRecipe:
        recipe = self.load_recipe()
        if section not in ("base", "face", "skin", "hair"):
            raise ValueError(f"Unknown recipe section '{section}'. Expected one of base, face, skin, hair.")
        sub = getattr(recipe, section)
        unknown = set(updates.keys()) - set(type(sub).model_fields.keys())
        if unknown:
            raise ValueError(f"Unknown field(s) for recipe.{section}: {sorted(unknown)}")
        validated = type(sub).model_validate({**sub.model_dump(), **updates})
        setattr(recipe, section, validated)
        save_json(recipe, self.recipe_path)
        return recipe

    def load_audit(self) -> IngestAudit:
        return load_json(IngestAudit, self.ingest_dir / "audit.json")

    def load_manifest(self) -> BaseTopologyManifest:
        return load_json(BaseTopologyManifest, self.base_dir / "base_manifest.json")

    def run_stage(self, stage: str, *, use_gpu_marigold: bool = True, gpu_policy: str = "fail_fast") -> dict[str, Any]:
        recipe = self.load_recipe()
        if stage == "ingest":
            audit = run_ingest(
                recipe.refs_dir,
                self.ingest_dir,
                mediapipe_model=find_mediapipe_face_model(),
                use_gpu_marigold=use_gpu_marigold,
                gpu_policy=gpu_policy,
            )
            return audit.model_dump()

        if stage == "base":
            adapter = DEFAULT_REGISTRY.create(recipe.base.adapter)
            manifest = adapter.build(recipe.base, self.base_dir)
            lm_path = build_base_landmark_map(
                manifest,
                self.base_dir / "landmark_map.json",
                mediapipe_model_path=find_mediapipe_face_model(),
            )
            manifest.landmark_map_path = str(lm_path)
            save_json(manifest, self.base_dir / "base_manifest.json")
            return manifest.model_dump()

        if stage == "fit_face":
            return run_fit_face(self.load_manifest(), self.load_audit(), recipe.face, self.face_dir)

        if stage == "skin":
            return run_bake_skin_pbr(self.load_manifest(), self.load_audit(), self.face_dir, recipe.skin, self.skin_dir)

        if stage == "hair":
            return run_hair_stage(
                self.load_manifest(),
                self.load_audit(),
                self.face_dir,
                self.skin_dir,
                recipe.hair,
                self.hair_dir,
                pixal3d_head_glb=recipe.face.coarse_target_mesh,
            )

        if stage == "eval":
            blend = self.hair_dir / "character_final.blend"
            glb = self.hair_dir / "character_final.glb"
            if not glb.exists():
                blend = self.skin_dir / "skin_baked.blend"
                glb = self.skin_dir / "skin_baked.glb"
            if not glb.exists():
                blend = self.face_dir / "face_fitted.blend"
                glb = self.face_dir / "face_fitted.glb"
            hyg = Path(__file__).resolve().parents[2] / "eval" / "run_hygiene.py"
            hygiene_failures: list[str] = []
            if hyg.exists() and ((self.hair_dir / "character_final.blend").exists() or (self.skin_dir / "skin_baked.blend").exists()):      # asset hygiene: manifold / no self-intersection / clean morphs / ROM-safe skinning (haired & bald/head builds!)
                import json as _json, subprocess, sys as _sys
                try:
                    r = subprocess.run(
                        [_sys.executable, str(hyg), "--run-dir", str(self.root), "--in-place"],
                        capture_output=True,
                        text=True,
                        timeout=1200,
                    )
                    print(f"[eval] mesh hygiene exit {r.returncode}")
                    self.eval_dir.mkdir(parents=True, exist_ok=True)
                    (self.eval_dir / "hygiene.log").write_text(r.stdout + "\n--- STDERR ---\n" + r.stderr, encoding="utf-8")
                    if r.returncode != 0:
                        hygiene_failures.append(f"mesh_hygiene_exit={r.returncode}")
                except subprocess.TimeoutExpired:
                    hygiene_failures.append("mesh_hygiene_timeout")
                rep_p = self.eval_dir / "hygiene_report.json"
                if rep_p.exists():
                    try:
                        hrep = _json.loads(rep_p.read_text(encoding="utf-8"))
                        for fl in hrep.get("failures", []):
                            if fl not in hygiene_failures:
                                hygiene_failures.append(str(fl))
                    except Exception:
                        pass
            try:      # cameras for the views without landmark-solved cameras (full-body, head profile/back, 3/4-back): silhouette-orbit solve on the final character
                from moppet.fit3d.body_cam import solve_run_cameras
                solve_run_cameras(self.root)
            except Exception as e:      # never block the evaluation on the auxiliary camera solve
                print(f"[eval] silhouette-orbit camera solve skipped: {e}")
            metrics, sheet = run_evaluation(
                blend,
                glb,
                self.load_audit(),
                self.eval_dir,
                cameras_json=self.face_dir / "cameras.json",
                max_hair_tris=recipe.hair.max_triangles + 10000,
            )
            if hygiene_failures:
                metrics.gate_failures.extend(hygiene_failures)
                metrics.passed_gates = False
                save_json(metrics, self.eval_dir / "metrics.json")
            return {
                "metrics": metrics.model_dump(),
                "compare_sheet": str(sheet),
                "overlay_sheet": str(self.eval_dir / "overlay_sheet.png"),
                "feature_errors": str(self.eval_dir / "feature_errors.json"),
                "glb_path": str(glb),
            }

        raise ValueError(f"Unknown stage '{stage}'. Valid stages: {STAGES}")

    def build(
        self,
        from_stage: str = "ingest",
        to_stage: str = "eval",
        *,
        use_gpu_marigold: bool = True,
        gpu_policy: str = "fail_fast",
    ) -> dict[str, Any]:
        if from_stage not in STAGES or to_stage not in STAGES:
            raise ValueError(f"Stages must be in {STAGES}")
        i0 = STAGES.index(from_stage)
        i1 = STAGES.index(to_stage)
        results: dict[str, Any] = {}
        for st in STAGES[i0 : i1 + 1]:
            results[st] = self.run_stage(st, use_gpu_marigold=use_gpu_marigold, gpu_policy=gpu_policy)
        return results
