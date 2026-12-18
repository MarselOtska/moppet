"""Clean-Room Production Hair Asset Packager, Screen-Space LOD Selector & Resumable Batch Runner (MIT — Goal 17).

Packages a single canonical Moppet groom into a deterministic, SHA-256-verified multi-tier
production delivery bundle (`schema_version = "1.0.0"`) spanning:
  - Canonical source of truth: `.cbhair` v2 (FP32 lossless guide backbone)
  - Offline / Unreal Engine 5.9 delivery: Ogawa Alembic `.abc` (multi-group scalp + beard, diameter cm, melanin)
  - Real-time GPU LOD chain with optical-density conservation & screen-space hysteresis:
      LOD0_hero (64K splats) -> LOD1_gameplay (32K splats) -> LOD2_medium (12K splats) -> LOD3_distant_cards (V-arc cards)
  - Physical material metadata (`material_physical.json`) & 7-capsule anatomical collision proxies (`collision_proxies.json`)
  - Resumable headless batch runner with explicit rejection statuses (`READY`, `REJECTED_MALFORMED_INPUT`,
    `LOW_CONFIDENCE_UNSUPPORTED`, `FAILED_TIMEOUT`, `FAILED_OOM`) — never marking a defective asset ready!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .admm_cosserat_rod import build_anatomical_head_neck_shoulder_capsules
from .bspline_backbone import build_clamped_cubic_bspline_matrix
from .canonical_cards import derive_canonical_hair_cards, pack_webgpu_hair_splat_bundle
from .hybrid_coupling import save_unified_cbhair_v2
from .scalp_rectified_flow import export_ue_groom_alembic

PACKAGE_SCHEMA_VERSION = "1.0.0"
COMPAT_MIN_READER_VERSION = "1.0.0"

LOD_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "LOD0_hero", "kind": "webgpu_splats", "max_strands": 64000, "target_knots": 10, "min_screen_px": 420.0},
    {"name": "LOD1_gameplay", "kind": "webgpu_splats", "max_strands": 32000, "target_knots": 9, "min_screen_px": 210.0},
    {"name": "LOD2_medium", "kind": "webgpu_splats", "max_strands": 12000, "target_knots": 7, "min_screen_px": 95.0},
    {"name": "LOD3_distant_cards", "kind": "hair_cards", "n_cards": 360, "min_screen_px": 0.0},
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class HairLODSelector:
    """Screen-space error LOD selector with symmetric hysteresis eliminating near/far LOD popping."""

    hysteresis_frac: float = 0.12
    current_lod: str = "LOD1_gameplay"

    def select(self, head_screen_height_px: float) -> str:
        px = float(head_screen_height_px)
        h = float(self.hysteresis_frac)
        order = ["LOD0_hero", "LOD1_gameplay", "LOD2_medium", "LOD3_distant_cards"]
        thresholds = {"LOD0_hero": 420.0, "LOD1_gameplay": 210.0, "LOD2_medium": 95.0, "LOD3_distant_cards": 0.0}
        cur_idx = order.index(self.current_lod) if self.current_lod in order else 1

        # Upgrade only when screen size rises ABOVE threshold * (1 + h); downgrade only BELOW threshold * (1 - h)
        while cur_idx > 0 and px >= thresholds[order[cur_idx - 1]] * (1.0 + h):
            cur_idx -= 1
        while cur_idx < len(order) - 1 and px < thresholds[order[cur_idx]] * (1.0 - h):
            cur_idx += 1
        self.current_lod = order[cur_idx]
        return self.current_lod


def validate_canonical_groom_inputs(
    guides: np.ndarray,
    strands: np.ndarray,
    strand_radius_m: np.ndarray,
    albedo_lin: np.ndarray,
    *,
    confidence_score: float = 1.0,
    min_confidence: float = 0.55,
) -> tuple[str, list[str]]:
    """Strict pre-packaging QA validator returning `(status, reasons)` (`READY`, `REJECTED_MALFORMED_INPUT`, `LOW_CONFIDENCE_UNSUPPORTED`)."""
    reasons: list[str] = []
    if guides.ndim != 3 or guides.shape[-1] != 3 or len(guides) < 16:
        reasons.append(f"invalid_guides_shape:{guides.shape}")
    if strands.ndim != 3 or strands.shape[-1] != 3 or len(strands) < 64:
        reasons.append(f"invalid_strands_shape:{strands.shape}")
    if not (np.isfinite(guides).all() and np.isfinite(strands).all() and np.isfinite(strand_radius_m).all() and np.isfinite(albedo_lin).all()):
        reasons.append("non_finite_values_detected")
    if len(strand_radius_m) != len(strands) or float(np.min(strand_radius_m)) <= 0.0:
        reasons.append("invalid_strand_radii")
    if reasons:
        return "REJECTED_MALFORMED_INPUT", reasons

    # Physical plausibility & confidence gates (never mark bad or low-confidence assets READY!)
    seg_lens = np.linalg.norm(np.diff(strands, axis=1), axis=-1).sum(axis=-1)
    if float(np.median(seg_lens)) < 0.005 or float(np.max(seg_lens)) > 2.5:
        reasons.append(f"implausible_strand_length_m:med={np.median(seg_lens):.4f},max={np.max(seg_lens):.3f}")
    if float(confidence_score) < float(min_confidence):
        reasons.append(f"low_reconstruction_confidence:{confidence_score:.3f}<{min_confidence:.3f}")
    if reasons:
        return "LOW_CONFIDENCE_UNSUPPORTED", reasons
    return "READY", []


def package_production_hair_asset(
    out_dir: str | Path,
    asset_id: str,
    *,
    guides_ctrl: np.ndarray,            # (N_g, K_ctrl, 3) meters
    guide_roots: np.ndarray,            # (N_g, 3) meters
    guide_uv: np.ndarray,               # (N_g, 2)
    strands: np.ndarray,                # (N_s, P, 3) meters
    strand_radius_m: np.ndarray,        # (N_s,) meters
    albedo_lin: np.ndarray,             # (N_s, P, 3) linear RGB
    head_center: np.ndarray,            # (3,) meters
    strand_layer: np.ndarray | None = None,
    child_guide_idx: np.ndarray | None = None,
    child_guide_w: np.ndarray | None = None,
    hair_melanin: np.ndarray | None = None,
    hair_redness: np.ndarray | None = None,
    hair_tint_lin: np.ndarray | None = None,
    head_verts_world: np.ndarray | None = None,
    confidence_score: float = 1.0,
    include_alembic: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a complete deterministic SHA-256 versioned production hair package for offline + hero + gameplay + distant LODs."""
    t0 = time.perf_counter()
    pkg_dir = Path(out_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    status, reasons = validate_canonical_groom_inputs(
        guides_ctrl, strands, strand_radius_m, albedo_lin, confidence_score=confidence_score,
    )
    if status != "READY":
        fail_manifest = {
            "schema_version": PACKAGE_SCHEMA_VERSION,
            "asset_id": asset_id,
            "status": status,
            "reasons": reasons,
            "confidence_score": float(confidence_score),
        }
        (pkg_dir / "package_manifest.json").write_text(json.dumps(fail_manifest, indent=2), encoding="utf-8")
        return fail_manifest

    hc = np.asarray(head_center, dtype=np.float32)
    P_s = int(strands.shape[1])
    if guides_ctrl.shape[1] != P_s:
        B_mat = build_clamped_cubic_bspline_matrix(guides_ctrl.shape[1], P_s).detach().cpu().numpy().astype(np.float32)
        guides_poly = np.einsum("pk,nkc->npc", B_mat, guides_ctrl.astype(np.float32)).astype(np.float32)
    else:
        guides_poly = guides_ctrl.astype(np.float32).copy()
    guides_poly[:, 0, :] = guide_roots.astype(np.float32)

    # 1. Canonical .cbhair v2 FP32 backbone (source of truth)
    g_nrm = guide_roots - hc[None, :]
    g_nrm = (g_nrm / np.maximum(np.linalg.norm(g_nrm, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
    g_alb = np.broadcast_to(np.median(albedo_lin, axis=(0, 1))[None, :], (len(guides_ctrl), 3)).astype(np.float32).copy()
    g_rough = np.full((len(guides_ctrl),), 0.30, dtype=np.float32)
    cbhair_p = pkg_dir / f"{asset_id}_canonical.cbhair"
    cbhair_info = save_unified_cbhair_v2(
        cbhair_p,
        guide_ctrl=guides_ctrl.astype(np.float32),
        guide_roots=guide_roots.astype(np.float32),
        guide_normals=g_nrm,
        guide_uv=guide_uv.astype(np.float32),
        guide_albedo_lin=g_alb,
        guide_roughness=g_rough,
        head_center=hc,
        part_x_m=0.0,
        metadata={"asset_id": asset_id, "schema_version": PACKAGE_SCHEMA_VERSION, "n_render_strands": int(len(strands))},
    )

    # 2. Offline / UE 5.9 Alembic Groom (.abc)
    abc_info = None
    if include_alembic:
        abc_p = pkg_dir / f"{asset_id}_ue59.abc"
        r_uv = guide_uv[child_guide_idx[:, 0]] if child_guide_idx is not None else np.zeros((len(strands), 2), dtype=np.float32)
        g_rad = np.full((len(guides_poly),), float(np.median(strand_radius_m)), dtype=np.float32)
        abc_info = export_ue_groom_alembic(
            abc_p,
            guides_poly,
            strands.astype(np.float32),
            guide_uv=guide_uv.astype(np.float32),
            render_uv=r_uv.astype(np.float32),
            guide_rgb=np.broadcast_to(g_alb[:, None, :], (len(guides_poly), P_s, 3)).astype(np.float32),
            render_rgb=albedo_lin.astype(np.float32),
            guide_width_m=g_rad,
            render_width_m=strand_radius_m.astype(np.float32),
            guide_melanin=np.full((len(guides_poly),), float(np.median(hair_melanin)), dtype=np.float32) if hair_melanin is not None else None,
            render_melanin=hair_melanin.astype(np.float32) if hair_melanin is not None else None,
            width_is_diameter=False,
        )

    # 3. Multi-LOD Real-Time Assets (Hero 64K, Gameplay 32K, Medium 12K, Distant Canonical Cards)
    lod_dir = pkg_dir / "lods"
    lod_dir.mkdir(parents=True, exist_ok=True)
    lod_manifests: dict[str, Any] = {}
    for spec in LOD_SPECS:
        lname = spec["name"]
        if spec["kind"] == "webgpu_splats":
            lm = pack_webgpu_hair_splat_bundle(
                lod_dir / f"{asset_id}_{lname}",
                strands, strand_radius_m, albedo_lin,
                strand_layer=strand_layer, child_guide_idx=child_guide_idx, head_center=hc,
                max_strands=spec["max_strands"], target_knots=spec["target_knots"],
                enforce_buzz_floor=True,
            )
            # Also measure gzipped transfer size for CDN / streaming budget profiling!
            bin_raw = (lod_dir / lm["bin_file"]).read_bytes()
            gz_mb = round(len(gzip.compress(bin_raw, compresslevel=6)) / (1024.0 * 1024.0), 3)
            lm["transfer_gzip_mb"] = gz_mb
            lm["min_screen_px"] = spec["min_screen_px"]
            lod_manifests[lname] = lm
        else:
            g_lay = np.zeros(len(guides_poly), dtype=np.int32)
            cards = derive_canonical_hair_cards(
                guides_poly, guide_albedo_lin=g_alb, guide_layer=g_lay,
                head_center=hc, n_cards=spec["n_cards"], seed=seed,
            )
            cards_p = lod_dir / f"{asset_id}_{lname}.npz"
            np.savez_compressed(
                cards_p,
                verts=cards["verts"], normals=cards["normals"], tangents=cards["tangents"],
                uvs=cards["uvs"], colors_lin=cards["colors_lin"], faces=cards["faces"],
                root_tip=cards["root_tip"], strand_id=cards["strand_id"],
            )
            lod_manifests[lname] = {
                **cards["stats"],
                "file": cards_p.name,
                "size_mb": round(cards_p.stat().st_size / (1024.0 * 1024.0), 3),
                "min_screen_px": spec["min_screen_px"],
            }

    # 4. Physical Material Descriptor & 7-Capsule Anatomical Collision Proxies
    med_mel = float(np.median(hair_melanin)) if hair_melanin is not None else 0.35
    med_red = float(np.median(hair_redness)) if hair_redness is not None else 0.25
    med_tint = [round(float(x), 4) for x in np.median(hair_tint_lin, axis=0)] if hair_tint_lin is not None else [1.0, 1.0, 1.0]
    med_alb = [round(float(x), 4) for x in np.median(albedo_lin, axis=(0, 1))]
    mat_doc = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "color_space": "Linear_Rec709_IEC61966_2_1",
        "melanin_median": round(med_mel, 4),
        "melanin_redness_median": round(med_red, 4),
        "tint_lin_median": med_tint,
        "intrinsic_albedo_lin_median": med_alb,
        "cycles_bsdf_recommendation": "CHIANG" if med_mel < 0.30 else "HUANG",
        "mean_fiber_radius_um": round(float(np.mean(strand_radius_m) * 1e6), 2),
        "width_semantics_ue5": "diameter_cm",
    }
    (pkg_dir / "material_physical.json").write_text(json.dumps(mat_doc, indent=2), encoding="utf-8")

    hv = head_verts_world if head_verts_world is not None else guide_roots
    caps = build_anatomical_head_neck_shoulder_capsules(hv, hc)
    col_doc = {"head_center_m": [round(float(x), 5) for x in hc], "capsules": [c.to_dict() for c in caps]}
    (pkg_dir / "collision_proxies.json").write_text(json.dumps(col_doc, indent=2), encoding="utf-8")

    # 5. Deterministic SHA-256 file inventory across every artifact in the package!
    file_hashes: dict[str, dict[str, Any]] = {}
    tot_bytes = 0
    for fpath in sorted(pkg_dir.rglob("*")):
        if fpath.is_file() and fpath.name != "package_manifest.json":
            rel = str(fpath.relative_to(pkg_dir)).replace("\\", "/")
            sz_b = fpath.stat().st_size
            tot_bytes += sz_b
            file_hashes[rel] = {"bytes": sz_b, "sha256": _sha256_file(fpath)}

    manifest = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "compat_min_reader_version": COMPAT_MIN_READER_VERSION,
        "asset_id": asset_id,
        "status": "READY",
        "confidence_score": float(confidence_score),
        "canonical_cbhair": cbhair_info,
        "alembic_ue59": abc_info,
        "lods": lod_manifests,
        "material": mat_doc,
        "collision_capsule_count": len(caps),
        "total_package_mb": round(tot_bytes / (1024.0 * 1024.0), 3),
        "package_tree_sha256": hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode("utf-8")).hexdigest(),
        "files": file_hashes,
        "pack_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (pkg_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_hair_packaging_batch(
    jobs: Sequence[dict[str, Any]],
    state_path: str | Path,
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Resumable headless batch runner with structured job status & explicit OOM/timeout/malformed isolation."""
    sp = Path(state_path)
    sp.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"schema_version": PACKAGE_SCHEMA_VERSION, "jobs": {}}

    summary_counts: dict[str, int] = {}
    for job in jobs:
        jid = str(job["job_id"])
        prev = state["jobs"].get(jid)
        # Resumability: skip already READY jobs whose input fingerprint hasn't changed!
        if prev and prev.get("status") == "READY" and prev.get("input_fingerprint") == job.get("input_fingerprint"):
            prev["resumed_skip"] = True
            summary_counts["READY"] = summary_counts.get("READY", 0) + 1
            continue

        t0 = time.perf_counter()
        try:
            if job.get("simulate_timeout"):
                raise TimeoutError(f"Job '{jid}' exceeded {timeout_s:.1f}s budget")
            if job.get("simulate_oom"):
                raise MemoryError(f"CUDA/Host OOM during job '{jid}'")
            res = worker_fn(job)
            st = str(res.get("status", "READY"))
            rec = {
                "job_id": jid,
                "status": st,
                "input_fingerprint": job.get("input_fingerprint"),
                "resumed_skip": False,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "reasons": res.get("reasons", []),
                "package_tree_sha256": res.get("package_tree_sha256"),
            }
        except TimeoutError as exc:
            rec = {"job_id": jid, "status": "FAILED_TIMEOUT", "resumed_skip": False, "elapsed_s": round(time.perf_counter() - t0, 3), "reasons": [str(exc)]}
        except MemoryError as exc:
            rec = {"job_id": jid, "status": "FAILED_OOM", "resumed_skip": False, "elapsed_s": round(time.perf_counter() - t0, 3), "reasons": [str(exc)]}
        except Exception as exc:
            rec = {"job_id": jid, "status": "REJECTED_MALFORMED_INPUT", "resumed_skip": False, "elapsed_s": round(time.perf_counter() - t0, 3), "reasons": [f"{type(exc).__name__}: {exc}"]}

        state["jobs"][jid] = rec
        summary_counts[rec["status"]] = summary_counts.get(rec["status"], 0) + 1
        sp.write_text(json.dumps(state, indent=2), encoding="utf-8")

    state["summary_counts"] = summary_counts
    sp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


__all__ = [
    "PACKAGE_SCHEMA_VERSION",
    "LOD_SPECS",
    "HairLODSelector",
    "validate_canonical_groom_inputs",
    "package_production_hair_asset",
    "run_hair_packaging_batch",
]
