"""G13 — Unit & fault-injection tests for headless DAG checkpoint/resume, cache invalidation, and license-enforced model routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from moppet.aaa2027.dag_service import (
    HeadlessPipelineDAG,
    LicenseEnforcedModelRouter,
    StageExecutionError,
)


def test_g13_checkpoint_resume_and_cache_invalidation(tmp_path: Path) -> None:
    calls = {"s1": 0, "s2": 0}

    def run_s1():
        calls["s1"] += 1
        return {"artifact": "mesh.npz"}

    def run_s2():
        calls["s2"] += 1
        return {"artifact": "baked.glb"}

    # Cold run
    dag1 = HeadlessPipelineDAG(tmp_path / "job_001", "job_001")
    r1 = dag1.execute_stage("ingest", run_s1, config={"res": 512}, input_hashes={"in": "abc"}, code_fingerprint="fp1")
    assert r1["cached"] is False
    r2 = dag1.execute_stage("materials", run_s2, config={"tex": 2048}, input_hashes={"mesh": "m1"}, code_fingerprint="fp1")
    assert r2["cached"] is False
    assert calls == {"s1": 1, "s2": 1}

    # Resumed run with identical hashes -> 100% cache hit (zero recompute!)
    dag2 = HeadlessPipelineDAG(tmp_path / "job_001", "job_001")
    r1b = dag2.execute_stage("ingest", run_s1, config={"res": 512}, input_hashes={"in": "abc"}, code_fingerprint="fp1")
    r2b = dag2.execute_stage("materials", run_s2, config={"tex": 2048}, input_hashes={"mesh": "m1"}, code_fingerprint="fp1")
    assert r1b["cached"] is True and r2b["cached"] is True
    assert calls == {"s1": 1, "s2": 1}

    # Config or code version upgrade -> cache invalidated cleanly!
    r2c = dag2.execute_stage("materials", run_s2, config={"tex": 4096}, input_hashes={"mesh": "m1"}, code_fingerprint="fp2")
    assert r2c["cached"] is False
    assert calls["s2"] == 2


def test_g13_tampered_artifact_never_reused_as_cache_hit(tmp_path: Path) -> None:
    """Regression test for CB-18 / audit/aaa2027/logs/cache_probe.json."""
    art = tmp_path / "job_tamper" / "artifact.txt"
    runs = 0

    def run_stage() -> dict[str, str]:
        nonlocal runs
        runs += 1
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_text("right", encoding="utf-8")
        return {"artifact": str(art)}

    dag1 = HeadlessPipelineDAG(tmp_path / "job_tamper", "job_tamper")
    r1 = dag1.execute_stage("ingest", run_stage, config={"k": 1}, input_hashes={"in": "abc"}, code_fingerprint="fp1")
    assert r1["cached"] is False
    assert art.read_text(encoding="utf-8") == "right"

    # Tamper artifact on disk with identical dependency key -> MUST NOT return cached=True!
    art.write_text("wrong", encoding="utf-8")
    dag2 = HeadlessPipelineDAG(tmp_path / "job_tamper", "job_tamper")
    r2 = dag2.execute_stage("ingest", run_stage, config={"k": 1}, input_hashes={"in": "abc"}, code_fingerprint="fp1")
    assert r2["cached"] is False
    assert runs == 2
    assert art.read_text(encoding="utf-8") == "right"
    assert r2.get("rebuilt_reasons")


def test_g13_fault_injection_matrix_never_marks_invalid_job_passed(tmp_path: Path) -> None:
    # Covers all 8 G13 fault-injection scenarios:
    # missing weights, corrupt image, unsupported input, OOM, subprocess timeout, malformed mesh, shader failure, invalid export
    scenarios = [
        ("missing_weights", lambda: (_ for _ in ()).throw(StageExecutionError("reconstruct", "ERR_MISSING_WEIGHTS", "permanent", "weights missing"))),
        ("corrupt_image", lambda: (_ for _ in ()).throw(StageExecutionError("ingest", "ERR_CORRUPT_IMAGE", "permanent", "bad png"))),
        ("unsupported_input", lambda: (_ for _ in ()).throw(StageExecutionError("normalize", "ERR_UNSUPPORTED_INPUT", "low_confidence", "multi-subject"))),
        ("oom", lambda: (_ for _ in ()).throw(MemoryError("CUDA OOM 24GiB"))),
        ("subprocess_timeout", lambda: (_ for _ in ()).throw(TimeoutError("Blender timed out after 300s"))),
        ("malformed_mesh", lambda: {"non_manifold": 42}),
        ("shader_failure", lambda: (_ for _ in ()).throw(StageExecutionError("runtime_render", "ERR_SHADER_COMPILE", "permanent", "WGSL error"))),
        ("invalid_export", lambda: {"glb_valid": False}),
    ]

    for name, fn in scenarios:
        dag = HeadlessPipelineDAG(tmp_path / f"fault_{name}", f"fault_{name}", max_retries=1)
        val_fn = (
            (lambda out: out.get("non_manifold", 0) == 0 and out.get("glb_valid", True))
            if name in ("malformed_mesh", "invalid_export")
            else None
        )
        with pytest.raises(StageExecutionError):
            dag.execute_stage(name, fn, config={}, input_hashes={"x": name}, code_fingerprint="fp", validate_fn=val_fn)
        final = dag.finalize(passed=True)  # Even if caller passes True, recorded failures forbid PASSED!
        assert final["status"] == "FAILED", f"Fault {name} must NEVER be marked PASSED!"
        assert len(final["failures"]) >= 1
        assert (tmp_path / f"fault_{name}" / "dag_audit.jsonl").exists()


def test_g13_transient_retry_recovers_on_second_attempt(tmp_path: Path) -> None:
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("transient gpu stall")
        return {"ok": True}

    dag = HeadlessPipelineDAG(tmp_path / "retry_job", "retry_job", max_retries=2)
    res = dag.execute_stage("runtime_render", flaky, config={}, input_hashes={}, code_fingerprint="fp")
    assert res["cached"] is False
    assert state["n"] == 2
    assert dag.finalize(passed=True)["status"] == "PASSED"


def test_g13_license_enforced_model_router_quarantines_non_commercial() -> None:
    reg_p = Path("quality/aaa2027/model-registry.json")
    if not reg_p.exists():
        pytest.skip("model-registry.json not generated")
    router = LicenseEnforcedModelRouter(reg_p)
    # Marigold v1.1 OpenRAIL++ MUST be quarantined when commercial_release_only=True
    dec_v1 = router.select_model("marigold_normals_and_iid_v1_1", commercial_release_only=True)
    assert dec_v1.selected_model_id is None and dec_v1.commercial_allowed is False
    assert any("license_quarantined" in r["reason"] for r in dec_v1.rejected_candidates)
    # Generic "marigold" routes ONLY to Apache-2.0 marigold_v2_albedo while quarantining OpenRAIL++ v1.1
    dec_m = router.select_model("marigold", commercial_release_only=True)
    assert dec_m.selected_model_id == "marigold_v2_albedo" and dec_m.commercial_allowed is True
    assert any(
        r["id"] == "marigold_normals_and_iid_v1_1" and "license_quarantined" in r["reason"]
        for r in dec_m.rejected_candidates
    )
    # Apache-2.0 MediaPipe / DINOv2 / CC0 Vitruvian MUST be approved!
    dec_v = router.select_model("vitruvian", commercial_release_only=True)
    assert dec_v.selected_model_id is not None and dec_v.commercial_allowed is True
