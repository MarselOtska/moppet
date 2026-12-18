"""Plan V4 A01 — Comprehensive cache integrity, fault injection, and isolated branch-reuse tests (CB-18)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moppet.aaa2027.dag_service import (
    FIT_PIPES,
    HeadlessPipelineDAG,
    StageExecutionError,
    _write_minimal_test_glb,
    compare_glb_reproducibility,
    compute_stage_dependency_hash,
    default_dependency_versions,
    default_runtime_env,
    is_stage_deterministic_in_env,
    resolve_fit_pipe,
    run_a01_cache_verification,
)
from moppet.aaa2027.state import quality_root
from moppet.aaa2027.v4.evidence import check_record, disposition


def test_a01_corrupt_truncate_delete_replace_all_invalidate(tmp_path: Path) -> None:
    """Corrupt, truncate, delete, replace, and directory-tamper faults must never return cached=True."""
    for fault in (
        "corrupt_same_size",
        "truncate_zero",
        "truncate_half",
        "delete_file",
        "replace_with_other",
        "delete_manifest",
        "corrupt_manifest",
        "dir_extra_file",
        "dir_modified_file",
    ):
        jdir = tmp_path / f"job_{fault}"
        out_file = jdir / "mesh.bin"
        out_dir = jdir / "maps"
        other_file = jdir / "other.bin"
        other_file.parent.mkdir(parents=True, exist_ok=True)
        other_file.write_bytes(b"FOREIGN_ARTIFACT_BYTES_999999999")
        calls = 0

        def produce(f: Path = out_file, d: Path = out_dir) -> dict[str, str]:
            nonlocal calls
            calls += 1
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"CANONICAL_VALID_MESH_BYTES_00001")
            d.mkdir(parents=True, exist_ok=True)
            for p in d.glob("*"):
                p.unlink()
            (d / "albedo.bin").write_bytes(b"ALBEDO_OK_123456")
            return {"mesh": str(f), "maps_dir": str(d)}

        dag1 = HeadlessPipelineDAG(jdir, f"job_{fault}")
        r1 = dag1.execute_stage(
            "materials",
            produce,
            config={"tex": 2048},
            input_hashes={"src": "aaa"},
            code_fingerprint="fp_a01",
            expected_outputs=[out_file, out_dir],
            expected_schema={"mesh": "str", "maps_dir": "str"},
        )
        assert r1["cached"] is False
        assert calls == 1

        # Clean resume -> cache hit
        dag_clean = HeadlessPipelineDAG(jdir, f"job_{fault}")
        rc = dag_clean.execute_stage(
            "materials",
            produce,
            config={"tex": 2048},
            input_hashes={"src": "aaa"},
            code_fingerprint="fp_a01",
            expected_outputs=[out_file, out_dir],
            expected_schema={"mesh": "str", "maps_dir": "str"},
        )
        assert rc["cached"] is True
        assert calls == 1

        # Inject specific fault
        if fault == "corrupt_same_size":
            out_file.write_bytes(b"CANONICAL_VALID_MESH_BYTES_00002")
        elif fault == "truncate_zero":
            out_file.write_bytes(b"")
        elif fault == "truncate_half":
            out_file.write_bytes(b"CANONICAL_VALID")
        elif fault == "delete_file":
            out_file.unlink()
        elif fault == "replace_with_other":
            out_file.write_bytes(other_file.read_bytes())
        elif fault == "delete_manifest":
            (jdir / "stages" / "materials.manifest.json").unlink()
        elif fault == "corrupt_manifest":
            (jdir / "stages" / "materials.manifest.json").write_text("{not-json", encoding="utf-8")
        elif fault == "dir_extra_file":
            (out_dir / "rogue.bin").write_bytes(b"ROGUE")
        elif fault == "dir_modified_file":
            (out_dir / "albedo.bin").write_bytes(b"ALBEDO_BAD_99999")

        # Strict fail mode raises typed ERR_CACHE_INTEGRITY_FAILED
        dag_fail = HeadlessPipelineDAG(jdir, f"job_{fault}", on_corrupt_cache="fail")
        with pytest.raises(StageExecutionError) as exc_info:
            dag_fail.execute_stage(
                "materials",
                produce,
                config={"tex": 2048},
                input_hashes={"src": "aaa"},
                code_fingerprint="fp_a01",
                expected_outputs=[out_file, out_dir],
                expected_schema={"mesh": "str", "maps_dir": "str"},
            )
        assert exc_info.value.error_code == "ERR_CACHE_INTEGRITY_FAILED"

        # Rebuild mode must invalidate and cleanly regenerate valid artifacts
        dag_rebuild = HeadlessPipelineDAG(jdir, f"job_{fault}", on_corrupt_cache="rebuild")
        r2 = dag_rebuild.execute_stage(
            "materials",
            produce,
            config={"tex": 2048},
            input_hashes={"src": "aaa"},
            code_fingerprint="fp_a01",
            expected_outputs=[out_file, out_dir],
            expected_schema={"mesh": "str", "maps_dir": "str"},
        )
        assert r2["cached"] is False, f"{fault} falsely reused cache"
        assert calls == 2
        assert out_file.read_bytes() == b"CANONICAL_VALID_MESH_BYTES_00001"
        assert (out_dir / "albedo.bin").read_bytes() == b"ALBEDO_OK_123456"


def test_a01_version_dependency_model_config_changes_invalidate(tmp_path: Path) -> None:
    h_base = compute_stage_dependency_hash(
        "fit",
        {"steps": 100},
        {"img": "h1"},
        "fp1",
        dependency_versions={"numpy": "2.0.0"},
        model_versions={"marigold_v2": "rev1"},
        upstream_content_hashes={"ingest": "u1"},
    )
    assert h_base != compute_stage_dependency_hash(
        "fit",
        {"steps": 120},
        {"img": "h1"},
        "fp1",
        dependency_versions={"numpy": "2.0.0"},
        model_versions={"marigold_v2": "rev1"},
        upstream_content_hashes={"ingest": "u1"},
    )
    assert h_base != compute_stage_dependency_hash(
        "fit",
        {"steps": 100},
        {"img": "h1"},
        "fp2",
        dependency_versions={"numpy": "2.0.0"},
        model_versions={"marigold_v2": "rev1"},
        upstream_content_hashes={"ingest": "u1"},
    )
    assert h_base != compute_stage_dependency_hash(
        "fit",
        {"steps": 100},
        {"img": "h1"},
        "fp1",
        dependency_versions={"numpy": "2.1.0"},
        model_versions={"marigold_v2": "rev1"},
        upstream_content_hashes={"ingest": "u1"},
    )
    assert h_base != compute_stage_dependency_hash(
        "fit",
        {"steps": 100},
        {"img": "h1"},
        "fp1",
        dependency_versions={"numpy": "2.0.0"},
        model_versions={"marigold_v2": "rev2"},
        upstream_content_hashes={"ingest": "u1"},
    )
    assert h_base != compute_stage_dependency_hash(
        "fit",
        {"steps": 100},
        {"img": "h1"},
        "fp1",
        dependency_versions={"numpy": "2.0.0"},
        model_versions={"marigold_v2": "rev1"},
        upstream_content_hashes={"ingest": "u2"},
    )


def test_a01_interrupt_resume_and_diamond_branch_isolation(tmp_path: Path) -> None:
    # 1. Interrupted write leaves IN_PROGRESS without stage manifest -> resume rebuilds cleanly
    ji = tmp_path / "job_interrupt"
    art = ji / "stage_out.txt"
    calls_i = 0

    def flaky_write() -> dict[str, str]:
        nonlocal calls_i
        calls_i += 1
        art.write_text("partial_corrupt", encoding="utf-8")
        if calls_i == 1:
            raise RuntimeError("simulated power loss")
        art.write_text("complete_atomic", encoding="utf-8")
        return {"out": str(art)}

    dag_crash = HeadlessPipelineDAG(ji, "job_interrupt", max_retries=0)
    with pytest.raises(StageExecutionError):
        dag_crash.execute_stage("fit", flaky_write, config={}, input_hashes={"i": "1"}, code_fingerprint="fp")
    assert not (ji / "stages" / "fit.manifest.json").exists()

    dag_resume = HeadlessPipelineDAG(ji, "job_interrupt", max_retries=0)
    res_ok = dag_resume.execute_stage("fit", flaky_write, config={}, input_hashes={"i": "1"}, code_fingerprint="fp")
    assert res_ok["cached"] is False
    assert art.read_text(encoding="utf-8") == "complete_atomic"
    assert (ji / "stages" / "fit.manifest.json").is_file()

    # 2. Diamond DAG: ingest -> face -> detail, and ingest -> groom (independent branch)
    jd = tmp_path / "job_diamond"
    counts = {"ingest": 0, "face": 0, "detail": 0, "groom": 0}
    files = {k: jd / f"{k}.dat" for k in counts}

    def run_diamond(d: HeadlessPipelineDAG) -> dict[str, bool]:
        def mk(name: str, payload: bytes):
            def _fn() -> dict[str, str]:
                counts[name] += 1
                files[name].write_bytes(payload)
                return {"file": str(files[name])}

            return _fn

        r_in = d.execute_stage("ingest", mk("ingest", b"INGEST_1"), config={}, input_hashes={"in": "r"}, code_fingerprint="fp")
        r_fa = d.execute_stage(
            "face",
            mk("face", f"FACE_BUILD_{counts['face'] + 1}".encode()),
            config={},
            input_hashes={},
            upstream_stages=("ingest",),
            code_fingerprint="fp",
        )
        r_de = d.execute_stage(
            "detail",
            mk("detail", f"DETAIL_FOR_{files['face'].read_text(encoding='utf-8')}".encode()),
            config={},
            input_hashes={},
            upstream_stages=("face",),
            code_fingerprint="fp",
        )
        r_gr = d.execute_stage(
            "groom",
            mk("groom", b"GROOM_1"),
            config={},
            input_hashes={},
            upstream_stages=("ingest",),
            code_fingerprint="fp",
        )
        return {"ingest": r_in["cached"], "face": r_fa["cached"], "detail": r_de["cached"], "groom": r_gr["cached"]}

    c1 = run_diamond(HeadlessPipelineDAG(jd, "diamond"))
    assert c1 == {"ingest": False, "face": False, "detail": False, "groom": False}

    # Tamper 'face' artifact -> 'ingest' and independent 'groom' MUST reuse cache; 'face' and 'detail' MUST rebuild!
    files["face"].write_bytes(b"TAMPERED_FACE")
    c2 = run_diamond(HeadlessPipelineDAG(jd, "diamond"))
    assert c2 == {"ingest": True, "face": False, "detail": False, "groom": True}
    assert counts == {"ingest": 1, "face": 2, "detail": 2, "groom": 1}
    assert files["detail"].read_text(encoding="utf-8") == "DETAIL_FOR_FACE_BUILD_2"


def test_a01_cache_disabled_fresh_root_and_golden_assets_guard(tmp_path: Path) -> None:
    # Golden-assets write attempt must raise typed permanent error
    golden_ni_v2 = quality_root() / "golden-assets" / "rex_thorbo_ni_v2"
    with pytest.raises(StageExecutionError) as exc_info:
        HeadlessPipelineDAG(golden_ni_v2, "forbidden")
    assert exc_info.value.error_code == "ERR_GOLDEN_ASSET_WRITE_FORBIDDEN"

    # Fresh root with cache_enabled=False never reuses prior outputs and never reads golden-assets/rex_thorbo_ni_v2
    fresh = tmp_path / "fresh_root_nocache"
    calls = 0

    def stage_fn() -> dict[str, str]:
        nonlocal calls
        calls += 1
        p = fresh / f"out_{calls}.txt"
        p.write_text(f"build_{calls}", encoding="utf-8")
        return {"out": str(p)}

    dag = HeadlessPipelineDAG(fresh, "fresh_run", cache_enabled=False)
    r1 = dag.execute_stage("ingest", stage_fn, config={}, input_hashes={"x": "1"}, code_fingerprint="fp")
    r2 = dag.execute_stage("ingest", stage_fn, config={}, input_hashes={"x": "1"}, code_fingerprint="fp")
    assert r1["cached"] is False and r2["cached"] is False and calls == 2
    assert "rex_thorbo_ni_v2" not in (fresh / "dag_checkpoint.json").read_text(encoding="utf-8")


def test_a01_cli_verifier_emits_valid_v4_evidence(tmp_path: Path) -> None:
    res = run_a01_cache_verification(tmp_path / "A01")
    assert res["tampered_reused_stages"] == 0
    assert res["total_cases"] >= 16
    ev_path = Path(res["evidence"])
    rec = json.loads(ev_path.read_text(encoding="utf-8"))
    chk = check_record(rec)
    assert chk.accepted is True, chk.reasons
    assert chk.outcome == "pass"
    disp = disposition([rec], "A01.cache.tampered_reuse")
    assert disp["disposition"] == "SELF_CHECKED_PASS"
    assert disp["value"] == 0


def test_a01_runtime_env_torch_cuda_and_nondeterministic_guard(tmp_path: Path) -> None:
    deps = default_dependency_versions()
    assert "torch" in deps and "torch_cuda" in deps

    env0 = default_runtime_env({"MOPPET_DETERMINISTIC": "0", "MOPPET_FIT_DEVICE": "cuda"})
    env1 = default_runtime_env({"MOPPET_DETERMINISTIC": "1", "MOPPET_FIT_DEVICE": "cuda"})
    env_cpu = default_runtime_env({"MOPPET_DETERMINISTIC": "1", "MOPPET_FIT_DEVICE": "cpu"})
    assert env0["MOPPET_DETERMINISTIC"] == "0"
    assert env1["MOPPET_DETERMINISTIC"] == "1"
    assert is_stage_deterministic_in_env("fit_face", env=env0) is False
    assert is_stage_deterministic_in_env("fit_face", env=env1) is True
    assert is_stage_deterministic_in_env("materials", env=env0) is True

    h0 = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp", runtime_env=env0)
    h1 = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp", runtime_env=env1)
    h_cpu = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp", runtime_env=env_cpu)
    assert len({h0, h1, h_cpu}) == 3

    # Nondeterministic fit_face must NOT silently cache-hit on second run
    job_dir = tmp_path / "job_fit_nondet"
    out_p = job_dir / "fit.bin"
    calls = 0

    def run_fit() -> dict[str, str]:
        nonlocal calls
        calls += 1
        out_p.write_bytes(f"draw_{calls}".encode())
        return {"fit": str(out_p)}

    dag = HeadlessPipelineDAG(job_dir, "fit_nondet")
    r1 = dag.execute_stage("fit_face", run_fit, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=env0)
    r2 = dag.execute_stage("fit_face", run_fit, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=env0)
    assert r1["cached"] is False and r2["cached"] is False and calls == 2
    assert "nondeterministic_stage_reuse_refused" in r2.get("rebuilt_reasons", [])

    # Strict mode raises typed error instead of reusing stochastic draw
    dag_fail = HeadlessPipelineDAG(job_dir, "fit_nondet", on_nondeterministic_cache="fail")
    with pytest.raises(StageExecutionError) as exc_info:
        dag_fail.execute_stage("fit_face", run_fit, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=env0)
    assert exc_info.value.error_code == "ERR_NONDETERMINISTIC_CACHE_REUSE_FORBIDDEN"

    # Deterministic mode caches cleanly after first deterministic build
    dag_det = HeadlessPipelineDAG(tmp_path / "job_fit_det", "fit_det")
    out_det = tmp_path / "job_fit_det" / "fit.bin"
    det_calls = 0

    def run_det() -> dict[str, str]:
        nonlocal det_calls
        det_calls += 1
        out_det.write_bytes(b"deterministic_fit")
        return {"fit": str(out_det)}

    d1 = dag_det.execute_stage("fit_face", run_det, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=env1)
    d2 = dag_det.execute_stage("fit_face", run_det, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=env1)
    assert d1["cached"] is False and d2["cached"] is True and det_calls == 1


def test_a01_glb_reproducibility_comparator_tolerances(tmp_path: Path) -> None:
    pos = np.array([[0.0, 0.0, 1.6], [0.05, 0.0, 1.6], [0.0, 0.05, 1.6], [0.05, 0.05, 1.6]], dtype=np.float32)
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    tan = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    tan_jit = tan.copy()
    ang = np.radians(0.95)
    tan_jit[:3, 0] = np.cos(ang)
    tan_jit[:3, 1] = np.sin(ang)

    g1 = _write_minimal_test_glb(tmp_path / "a.glb", pos, nrm, tan)
    g2 = _write_minimal_test_glb(tmp_path / "b.glb", pos, nrm, tan_jit)
    res_ok = compare_glb_reproducibility(g1, g2)
    assert res_ok["passed"] is True
    assert res_ok["raw_file_bytes_identical"] is False
    assert res_ok["max_position_drift_mm"] == 0.0
    assert res_ok["tangent_differing_verts"] == 3
    assert res_ok["tangent_handedness_flips"] == 0
    assert 0.9 < res_ok["max_tangent_angle_deg"] < 1.0

    pos_bad = pos.copy()
    pos_bad[0, 0] += 0.00256
    g3 = _write_minimal_test_glb(tmp_path / "c.glb", pos_bad, nrm, tan)
    res_bad = compare_glb_reproducibility(g1, g3)
    assert res_bad["passed"] is False
    assert res_bad["max_position_drift_mm"] > 2.5

    tan_flip = tan.copy()
    tan_flip[1, 3] = -1.0
    g4 = _write_minimal_test_glb(tmp_path / "d.glb", pos, nrm, tan_flip)
    res_flip = compare_glb_reproducibility(g1, g4)
    assert res_flip["passed"] is False
    assert res_flip["tangent_handedness_flips"] == 1


def test_a01_fit_pipe_name_cache_key_and_set_fit_pipe_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from moppet.pipeline import PIPES, set_fit_pipe

    assert FIT_PIPES == ("standard", "deterministic")
    assert FIT_PIPES == PIPES

    # Precedence: explicit pipe arg > config['pipe'] > MOPPET_FIT_PIPE > MOPPET_DETERMINISTIC
    assert resolve_fit_pipe("standard", config={"pipe": "deterministic"}, env={"MOPPET_FIT_PIPE": "deterministic", "MOPPET_DETERMINISTIC": "1"}) == "standard"
    assert resolve_fit_pipe(None, config={"pipe": "deterministic"}, env={"MOPPET_FIT_PIPE": "standard", "MOPPET_DETERMINISTIC": "0"}) == "deterministic"
    assert resolve_fit_pipe(None, config={}, env={"MOPPET_FIT_PIPE": "standard", "MOPPET_DETERMINISTIC": "1"}) == "standard"
    assert resolve_fit_pipe(None, config={}, env={"MOPPET_DETERMINISTIC": "1"}) == "deterministic"
    assert resolve_fit_pipe(None, config={}, env={"MOPPET_DETERMINISTIC": "0"}) == "standard"
    with pytest.raises(ValueError, match="pipe must be one of"):
        resolve_fit_pipe("unknown_pipe")

    # Distinct cache keys for standard vs deterministic even when runtime_env is held fixed
    fixed_env = {
        "MOPPET_DETERMINISTIC": "1",
        "MOPPET_FIT_DEVICE": "cuda",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONHASHSEED": "0",
    }
    h_std = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp", runtime_env=fixed_env, pipe="standard")
    h_det = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp", runtime_env=fixed_env, pipe="deterministic")
    assert h_std != h_det
    assert default_runtime_env(fixed_env, pipe="standard")["MOPPET_FIT_PIPE"] == "standard"
    assert default_runtime_env(fixed_env, pipe="deterministic")["MOPPET_FIT_PIPE"] == "deterministic"

    # Integration with moppet.pipeline.set_fit_pipe
    monkeypatch.delenv("MOPPET_FIT_PIPE", raising=False)
    monkeypatch.delenv("MOPPET_DETERMINISTIC", raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    set_fit_pipe("standard")
    assert resolve_fit_pipe() == "standard"
    assert default_runtime_env()["MOPPET_FIT_PIPE"] == "standard"
    h_proc_std = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp")
    set_fit_pipe("deterministic")
    assert resolve_fit_pipe() == "deterministic"
    assert default_runtime_env()["MOPPET_FIT_PIPE"] == "deterministic"
    h_proc_det = compute_stage_dependency_hash("fit_face", {}, {"in": "x"}, "fp")
    assert h_proc_std != h_proc_det

    # DAG stage caches on matching pipe, invalidates on pipe switch, and records fit_pipe in manifest
    jdir = tmp_path / "job_pipe_switch"
    art = jdir / "mat.bin"
    calls = 0

    def run_mat() -> dict[str, str]:
        nonlocal calls
        calls += 1
        art.write_bytes(f"mat_{calls}".encode())
        return {"mat": str(art)}

    dag = HeadlessPipelineDAG(jdir, "job_pipe_switch")
    r1 = dag.execute_stage("materials", run_mat, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=fixed_env, pipe="deterministic")
    r2 = dag.execute_stage("materials", run_mat, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=fixed_env, pipe="deterministic")
    r3 = dag.execute_stage("materials", run_mat, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=fixed_env, pipe="standard")
    assert r1["cached"] is False and r1["fit_pipe"] == "deterministic"
    assert r2["cached"] is True and r2["fit_pipe"] == "deterministic"
    assert r3["cached"] is False and r3["fit_pipe"] == "standard"
    assert calls == 2
    man = json.loads((jdir / "stages" / "materials.manifest.json").read_text(encoding="utf-8"))
    assert man["fit_pipe"] == "standard"

    # Stochastic fit_face on pipe='standard' refuses silent reuse even if MOPPET_DETERMINISTIC='1' is in env
    assert is_stage_deterministic_in_env("fit_face", env=fixed_env, pipe="standard") is False
    assert is_stage_deterministic_in_env("fit_face", env=fixed_env, pipe="deterministic") is True
    jfit = tmp_path / "job_pipe_std_fit"
    fit_out = jfit / "fit.bin"
    fit_calls = 0

    def run_fit() -> dict[str, str]:
        nonlocal fit_calls
        fit_calls += 1
        fit_out.write_bytes(f"fit_{fit_calls}".encode())
        return {"fit": str(fit_out)}

    dag_fit = HeadlessPipelineDAG(jfit, "job_pipe_std_fit", pipe="standard")
    f1 = dag_fit.execute_stage("fit_face", run_fit, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=fixed_env)
    f2 = dag_fit.execute_stage("fit_face", run_fit, config={}, input_hashes={"in": "1"}, code_fingerprint="fp", runtime_env=fixed_env)
    assert f1["cached"] is False and f2["cached"] is False and fit_calls == 2
    assert "nondeterministic_stage_reuse_refused" in f2.get("rebuilt_reasons", [])


def test_a01_cli_verifier_detached_main_legacy_evidence_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression lock: run_a01_cache_verification works on detached main evidence.py (no source/provenance)."""
    from moppet.aaa2027.v4 import evidence as ev_mod

    captured: dict[str, object] = {}

    def legacy_make_record(
        criterion: str,
        *,
        role: str,
        subject_path: Path,
        subject_asset: str,
        evaluator_path: Path,
        evaluator_version: str,
        value: object,
        n: int,
        artifacts: list[Path],
        extra: dict[str, object] | None = None,
        notes: str = "",
    ) -> dict[str, object]:
        captured["criterion"] = criterion
        captured["value"] = value
        return {
            "criterion": criterion,
            "role": role,
            "value": value,
            "n": n,
            "extra": extra or {},
            "notes": notes,
        }

    monkeypatch.setattr(ev_mod, "make_record", legacy_make_record)
    monkeypatch.delattr(ev_mod, "provenance", raising=False)
    res = run_a01_cache_verification(tmp_path / "A01_legacy")
    assert res["tampered_reused_stages"] == 0
    assert captured["criterion"] == "A01.cache.tampered_reuse"
    assert captured["value"] == 0
    report = json.loads(Path(res["report"]).read_text(encoding="utf-8"))
    assert report["criterion_results"]["A01.cache.tampered_reuse"]["criterion"] == "A01.cache.tampered_reuse"
    assert "provenance" not in report


def test_a01_cc0_provenance_in_model_versions_invalidates_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from moppet.aaa2027.dag_service import default_model_versions

    cc0_a = tmp_path / "cc0_a"
    png_a = cc0_a / "textures" / "4K_png"
    png_a.mkdir(parents=True)
    (png_a / "Sclera_Color.1005.png").write_bytes(b"A_SCLERA_1")
    (png_a / "Light_Skin_Color.1001.png").write_bytes(b"A_SKIN_1")

    monkeypatch.setenv("MOPPET_VITRUVIAN_DIR", str(cc0_a))
    mv1 = default_model_versions()
    assert mv1["vitruvian_cc0_source"] == "env"
    h1 = compute_stage_dependency_hash("materials", {}, {"in": "x"}, "fp")

    (png_a / "Sclera_Color.1005.png").write_bytes(b"A_SCLERA_2_MODIFIED")
    mv2 = default_model_versions()
    h2 = compute_stage_dependency_hash("materials", {}, {"in": "x"}, "fp")
    assert mv1["vitruvian_cc0_bundle_sha256"] != mv2["vitruvian_cc0_bundle_sha256"]
    assert h1 != h2

    monkeypatch.setenv("MOPPET_VITRUVIAN_DIR", "disable")
    mv_dis = default_model_versions()
    h_dis = compute_stage_dependency_hash("materials", {}, {"in": "x"}, "fp")
    assert mv_dis["vitruvian_cc0_source"] == "disabled"
    assert h_dis not in (h1, h2)

