"""Unit tests for Goal 17 — Production Hair Asset Packaging, Hysteresis LODs & Resumable Batch Fault Isolation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.hair.packaging import (
    HairLODSelector,
    PACKAGE_SCHEMA_VERSION,
    package_production_hair_asset,
    run_hair_packaging_batch,
)


def _synth_groom(n_g: int = 32, n_s: int = 256, n_p: int = 12, seed: int = 17):
    rng = np.random.default_rng(seed)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    roots = hc[None, :] + rng.normal(0.0, 0.06, size=(n_g, 3)).astype(np.float32)
    t = np.linspace(0.0, 1.0, n_p, dtype=np.float32)[None, :, None]
    guides = roots[:, None, :] + np.array([[[0.0, 0.0, -0.15]]], dtype=np.float32) * t
    strands = hc[None, None, :] + rng.normal(0.0, 0.06, size=(n_s, 1, 3)).astype(np.float32) + np.array([[[0.0, 0.0, -0.15]]], dtype=np.float32) * t
    uv = rng.uniform(0.0, 1.0, size=(n_g, 2)).astype(np.float32)
    rad = np.full((n_s,), 4.2e-5, dtype=np.float32)
    alb = np.full((n_s, n_p, 3), [0.35, 0.30, 0.25], dtype=np.float32)
    mel = np.full((n_s, n_p), 0.12, dtype=np.float32)
    return guides, roots, uv, strands, rad, alb, mel, hc


def test_deterministic_packaging_and_hysteresis_lod_selector(tmp_path: Path):
    guides, roots, uv, strands, rad, alb, mel, hc = _synth_groom()
    m1 = package_production_hair_asset(
        tmp_path / "pkg1", "demo",
        guides_ctrl=guides, guide_roots=roots, guide_uv=uv, strands=strands,
        strand_radius_m=rad, albedo_lin=alb, head_center=hc, hair_melanin=mel, seed=17,
    )
    m2 = package_production_hair_asset(
        tmp_path / "pkg2", "demo",
        guides_ctrl=guides, guide_roots=roots, guide_uv=uv, strands=strands,
        strand_radius_m=rad, albedo_lin=alb, head_center=hc, hair_melanin=mel, seed=17,
    )
    assert m1["status"] == "READY"
    assert m1["schema_version"] == PACKAGE_SCHEMA_VERSION
    assert set(m1["lods"].keys()) == {"LOD0_hero", "LOD1_gameplay", "LOD2_medium", "LOD3_distant_cards"}
    # Exact deterministic packaging check on binary artifacts (excluding zip/npz timestamps? check .bin & .abc & .cbhair!)
    for rel in ("demo_canonical.cbhair", "demo_ue59.abc", "lods/demo_LOD0_hero.bin", "lods/demo_LOD1_gameplay.bin", "material_physical.json", "collision_proxies.json"):
        assert m1["files"][rel]["sha256"] == m2["files"][rel]["sha256"], f"Non-deterministic hash on {rel}"

    # Verify hysteresis prevents LOD thrashing around boundary (420px +/- 12% -> [369.6, 470.4])
    sel = HairLODSelector(hysteresis_frac=0.12, current_lod="LOD1_gameplay")
    assert sel.select(440.0) == "LOD1_gameplay"  # inside hysteresis band -> no pop!
    assert sel.select(480.0) == "LOD0_hero"      # above 420 * 1.12 -> upgrades cleanly
    assert sel.select(400.0) == "LOD0_hero"      # stays LOD0 inside hysteresis band!
    assert sel.select(360.0) == "LOD1_gameplay"  # below 420 * 0.88 -> downgrades cleanly
    assert sel.select(60.0) == "LOD3_distant_cards"


def test_resumable_batch_rejects_malformed_low_conf_oom_timeout(tmp_path: Path):
    guides, roots, uv, strands, rad, alb, mel, hc = _synth_groom()
    nan_strands = strands.copy()
    nan_strands[0, 0, 0] = np.nan

    def _worker(job: dict):
        if job["kind"] == "good":
            return package_production_hair_asset(
                tmp_path / job["job_id"], job["job_id"],
                guides_ctrl=guides, guide_roots=roots, guide_uv=uv, strands=strands,
                strand_radius_m=rad, albedo_lin=alb, head_center=hc, include_alembic=False,
            )
        if job["kind"] == "nan":
            return package_production_hair_asset(
                tmp_path / job["job_id"], job["job_id"],
                guides_ctrl=guides, guide_roots=roots, guide_uv=uv, strands=nan_strands,
                strand_radius_m=rad, albedo_lin=alb, head_center=hc, include_alembic=False,
            )
        return package_production_hair_asset(
            tmp_path / job["job_id"], job["job_id"],
            guides_ctrl=guides, guide_roots=roots, guide_uv=uv, strands=strands,
            strand_radius_m=rad, albedo_lin=alb, head_center=hc, confidence_score=0.25, include_alembic=False,
        )

    jobs = [
        {"job_id": "j_good", "kind": "good", "input_fingerprint": "fp1"},
        {"job_id": "j_nan", "kind": "nan", "input_fingerprint": "fp2"},
        {"job_id": "j_lowconf", "kind": "lowconf", "input_fingerprint": "fp3"},
        {"job_id": "j_oom", "kind": "good", "input_fingerprint": "fp4", "simulate_oom": True},
        {"job_id": "j_timeout", "kind": "good", "input_fingerprint": "fp5", "simulate_timeout": True},
    ]
    st_path = tmp_path / "batch_state.json"
    st1 = run_hair_packaging_batch(jobs, st_path, _worker)
    assert st1["jobs"]["j_good"]["status"] == "READY"
    assert st1["jobs"]["j_nan"]["status"] == "REJECTED_MALFORMED_INPUT"
    assert st1["jobs"]["j_lowconf"]["status"] == "LOW_CONFIDENCE_UNSUPPORTED"
    assert st1["jobs"]["j_oom"]["status"] == "FAILED_OOM"
    assert st1["jobs"]["j_timeout"]["status"] == "FAILED_TIMEOUT"

    # Re-run batch -> j_good MUST resume/skip cleanly!
    st2 = run_hair_packaging_batch(jobs[:1], st_path, _worker)
    assert st2["jobs"]["j_good"]["resumed_skip"] is True


def test_adaptive_lod_retention_protects_short_buzz_and_sparse_guides():
    """Regression test for ISSUE-G18-03: short <3.5cm buzz cuts & sparse guides resist bald-spot over-decimation."""
    from moppet.hair.canonical_cards import compute_adaptive_lod_retention

    t = np.linspace(0.0, 1.0, 10, dtype=np.float32)[None, :, None]
    # Sparse 600-guide short buzz (2.0 cm) requesting 50% decimation -> protected >= 88%
    buzz_sparse = np.zeros((600, 10, 3), dtype=np.float32) + np.array([[[0.0, 0.0, 0.020]]], dtype=np.float32) * t
    nk_b, od_b = compute_adaptive_lod_retention(buzz_sparse, 300)
    assert nk_b >= int(600 * 0.88)
    assert od_b >= 1.0

    # Dense 125K long salon groom (18 cm) requesting 32K -> decimates freely to 32K
    long_dense = np.zeros((20_000, 10, 3), dtype=np.float32) + np.array([[[0.0, 0.0, 0.18]]], dtype=np.float32) * t
    nk_l, od_l = compute_adaptive_lod_retention(long_dense, 10_000)
    assert nk_l == 10_000
    assert abs(od_l - (2.0 ** 0.38)) < 1e-3
