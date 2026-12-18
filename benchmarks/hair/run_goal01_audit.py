"""Goal 01 — Build Frozen Manifests, Run Reference Consistency Audit, Camera Calibration Grids,
Raw Mask Audits & LOVO/LOQO Diagnostics (MIT).

Generates all Goal 01 evidence artifacts under `benchmarks/hair/`:
  - `manifests/dev_manifest.json` (with SHA-256 hashes & zero-leakage validation)
  - `manifests/sealed_protocol.json` (immutable sealed test set contract)
  - `diagnostics/goal01/ref_consistency_report.json` + uncertainty masks
  - `diagnostics/goal01/<char>_calibration_grid.png` (bare head + scalp + ear pinna + axes reprojection)
  - `diagnostics/goal01/<run>_raw_mask_audit.png` (ref hair, depth-aware visible skin, visible ear, pred alpha, TP/FP/FN, bleed)
  - `diagnostics/goal01/goal01_reconciled_metrics.json` (raw + confidence-weighted + LOVO/LOQO splits + exact raw count reconciliation)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_scalp import rasterize_mesh_region_mask
from moppet.hair.eval_metrics import (
    aggregate_hair_metrics,
    compute_depth_aware_visible_labels,
    compute_manifest_sha256,
    evaluate_hair_view,
    project_opencv_exact,
    validate_reference_consistency,
    validate_split_manifest,
)

REF_MOPPET = REPO_ROOT.parent / "moppet"
BENCH_ROOT = REPO_ROOT / "benchmarks" / "hair"
MANIFEST_DIR = BENCH_ROOT / "manifests"
DIAG_DIR = BENCH_ROOT / "diagnostics" / "goal01"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_rgb_u8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_mask_f32(path: Path, hw: tuple[int, int] | None = None) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
    else:
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(path)
        if im.ndim == 3:
            im = im[..., -1]
        arr = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    if hw is not None and arr.shape[:2] != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return np.clip(arr, 0.0, 1.0)


def _scale_K(cam: dict[str, Any], W: int, H: int) -> np.ndarray:
    K = np.asarray(cam["K"], dtype=np.float64).copy()
    cw = float(cam.get("width", W))
    ch = float(cam.get("height", H))
    if abs(cw - W) > 0.5 or abs(ch - H) > 0.5:
        K[0, :] *= float(W) / cw
        K[1, :] *= float(H) / ch
    return K


def _build_dev_manifest() -> dict[str, Any]:
    """Assemble frozen dev/dev-val manifest directly from step0_report.json with exact SHA-256 hashes."""
    base_vela = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    rep_vela = json.loads((base_vela / "step0_report.json").read_text(encoding="utf-8"))
    vela_head = base_vela / "face_fitted_ear_aligned.npz"
    vela_scalp = base_vela / "canonical_scalp.npz"

    base_rex = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rep_rex = json.loads((base_rex / "step0_report.json").read_text(encoding="utf-8"))
    rex_head = Path(rep_rex["face_fitted_npz"])
    rex_scalp = Path(rep_rex["canonical_scalp_npz"])

    def _collect_views(rep0: dict[str, Any], view_specs: list[tuple[str, str]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for vname, quadrant in view_specs:
            cd = rep0["cams"][vname]
            ref_rgb = Path(cd["image_path"])
            hm = Path(cd["masks_dir"]) / "hair.png"
            sm = Path(cd["masks_dir"]) / "skin.png"
            fg_raw = Path(cd.get("raw_masks_dir", cd["masks_dir"])) / "head_silhouette.png"
            fg = fg_raw if fg_raw.exists() else (Path(cd["masks_dir"]) / "head_silhouette.png")
            bd = Path(cd["bare_depth_npy"])
            out[vname] = {
                "quadrant": quadrant,
                "ref_rgb": str(ref_rgb),
                "ref_rgb_sha256": sha256_file(ref_rgb),
                "bare_rgb": str(Path(cd["bare_png"])),
                "hair_mask": str(hm),
                "hair_mask_sha256": sha256_file(hm),
                "skin_mask": str(sm),
                "skin_mask_sha256": sha256_file(sm),
                "fg_mask": str(fg) if fg.exists() else None,
                "bare_depth": str(bd),
                "bare_depth_sha256": sha256_file(bd),
                "camera": {
                    "K": cd["K_res"],
                    "R": cd["R"],
                    "t": cd["t"],
                    "width": int(cd["res_w"]),
                    "height": int(cd["res_h"]),
                },
            }
        return out

    vela_specs = [
        ("03-01-front-head", "front"),
        ("03-02-45-degree-head", "front_3q"),
        ("03-03-profile-head", "side"),
        ("03-04-3-quartes-back-head", "rear_3q"),
        ("03-05-back-head", "back"),
    ]
    rex_specs = [
        ("03-01-head-front", "front"),
        ("03-02-head-45-degree", "front_3q"),
        ("03-03-head-profile", "side"),
        ("03-04-head-3quarter-back", "rear_3q"),
        ("03-05-head-back", "back"),
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "description": (
            "Frozen development & development-validation manifest for Moppet Hair Fidelity Roadmap. "
            "Previously inspected 03-04 rear three-quarter views are explicitly classified as dev_val "
            "(NEVER sealed final test). Sealed identities & unseen synthetic families are disjoint."
        ),
        "units": "meters (world Z-up, face toward -Y, character left +X)",
        "color_space": "sRGB display PNG (IEC 61966-2-1 EOTF -> linear -> CIE XYZ D65 -> Lab -> CIEDE2000)",
        "splits": {
            "dev_identities": ["vela_marr", "rex_thorbo"],
            "sealed_identities": [
                "synth_sealed_01_straight_long",
                "synth_sealed_02_wavy_layered",
                "synth_sealed_03_curly_bob",
                "synth_sealed_04_coily_afro",
                "synth_sealed_05_spiky_short",
                "synth_sealed_06_cropped_buzz",
                "synth_sealed_07_bangs_swept",
                "synth_sealed_08_asym_undercut",
                "synth_sealed_09_pompadour",
                "synth_sealed_10_twin_part_long",
                "synth_sealed_11_beard_short_saltpepper",
                "synth_sealed_12_beard_full_wavy",
            ],
            "synthetic_train_families": [
                "straight_medium",
                "wavy_draped",
                "curly_medium",
                "short_textured",
                "layered_bob",
                "swept_side_part",
                "fringe_bangs",
                "slicked_back",
            ],
            "synthetic_val_families": [
                "tight_coil_crown",
                "long_layered_wave",
                "spiky_quiff",
                "short_fade_crop",
            ],
            "synthetic_sealed_families": [
                "sealed_coily_afro_volume",
                "sealed_asymmetric_undercut",
                "sealed_curtain_bangs_long",
                "sealed_pompadour_swept",
                "sealed_dense_curls_shoulder",
                "sealed_buzz_receding_hairline",
            ],
        },
        "cases": {
            "vela_iter5_4v": {
                "identity": "vela_marr",
                "split": "dev",
                "license": "Project internal studio reference (ComfyUI generated, no third-party human PII)",
                "head_mesh_npz": str(vela_head),
                "scalp_npz": str(vela_scalp),
                "train_views": [
                    "03-01-front-head",
                    "03-02-45-degree-head",
                    "03-03-profile-head",
                    "03-05-back-head",
                ],
                "dev_val_views": ["03-04-3-quartes-back-head"],
                "sealed_views": [],
                "lovo_folds": {
                    "leave_front": {"train": ["03-02-45-degree-head", "03-03-profile-head", "03-04-3-quartes-back-head", "03-05-back-head"], "eval": ["03-01-front-head"]},
                    "leave_front3q": {"train": ["03-01-front-head", "03-03-profile-head", "03-04-3-quartes-back-head", "03-05-back-head"], "eval": ["03-02-45-degree-head"]},
                    "leave_profile": {"train": ["03-01-front-head", "03-02-45-degree-head", "03-04-3-quartes-back-head", "03-05-back-head"], "eval": ["03-03-profile-head"]},
                    "leave_rear3q": {"train": ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"], "eval": ["03-04-3-quartes-back-head"]},
                    "leave_back": {"train": ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-04-3-quartes-back-head"], "eval": ["03-05-back-head"]},
                },
                "loqo_folds": {
                    "leave_posterior_quadrant": {"train": ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head"], "eval": ["03-04-3-quartes-back-head", "03-05-back-head"]},
                    "leave_lateral_rear_quadrant": {"train": ["03-01-front-head", "03-02-45-degree-head", "03-05-back-head"], "eval": ["03-03-profile-head", "03-04-3-quartes-back-head"]},
                },
                "views": _collect_views(rep_vela, vela_specs),
            },
            "thorbo_iter2_4v": {
                "identity": "rex_thorbo",
                "split": "dev",
                "license": "Project internal studio reference (ComfyUI generated, no third-party human PII)",
                "head_mesh_npz": str(rex_head),
                "scalp_npz": str(rex_scalp),
                "train_views": [
                    "03-01-head-front",
                    "03-02-head-45-degree",
                    "03-03-head-profile",
                    "03-05-head-back",
                ],
                "dev_val_views": ["03-04-head-3quarter-back"],
                "sealed_views": [],
                "lovo_folds": {
                    "leave_front": {"train": ["03-02-head-45-degree", "03-03-head-profile", "03-04-head-3quarter-back", "03-05-head-back"], "eval": ["03-01-head-front"]},
                    "leave_front3q": {"train": ["03-01-head-front", "03-03-head-profile", "03-04-head-3quarter-back", "03-05-head-back"], "eval": ["03-02-head-45-degree"]},
                    "leave_profile": {"train": ["03-01-head-front", "03-02-head-45-degree", "03-04-head-3quarter-back", "03-05-head-back"], "eval": ["03-03-head-profile"]},
                    "leave_rear3q": {"train": ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"], "eval": ["03-04-head-3quarter-back"]},
                    "leave_back": {"train": ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-04-head-3quarter-back"], "eval": ["03-05-head-back"]},
                },
                "loqo_folds": {
                    "leave_posterior_quadrant": {"train": ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile"], "eval": ["03-04-head-3quarter-back", "03-05-head-back"]},
                    "leave_lateral_rear_quadrant": {"train": ["03-01-head-front", "03-02-head-45-degree", "03-05-head-back"], "eval": ["03-03-head-profile", "03-04-head-3quarter-back"]},
                },
                "views": _collect_views(rep_rex, rex_specs),
            },
        },
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    return manifest


def _build_sealed_protocol(dev_manifest: dict[str, Any]) -> dict[str, Any]:
    proto = {
        "schema_version": "1.0",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "status": "LOCKED_PROTOCOL_PENDING_SYNTHETIC_GENERATION_IN_GOAL_06",
        "rules": [
            "Zero overlap between dev_identities / synthetic_train_families / synthetic_val_families and sealed_identities / synthetic_sealed_families.",
            "Sealed identities & images MUST NOT be inspected, tuned on, or used for checkpoint selection prior to Goal 18.",
            "Execute `hairbench certify --release <frozen_commit> --manifest <sealed_manifest>` ONCE on the frozen release candidate.",
            "If certification fails, retire the exposed sealed set immediately and generate a fresh seed-disjoint sealed set for the next attempt.",
            "Honesty constraint: only 2 multi-view real/reference human packs (Vela Marr, Rex Thorbo) exist locally; broad style certification relies on 12 unseen clean-room synthetic ground-truth grooms spanning all supported families, so real-world generalization scope must be documented accurately.",
        ],
        "reserved_sealed_identities": dev_manifest["splits"]["sealed_identities"],
        "reserved_sealed_families": dev_manifest["splits"]["synthetic_sealed_families"],
        "sealed_seed_range": [900000, 999999],
        "dev_manifest_sha256": dev_manifest["manifest_sha256"],
    }
    proto["protocol_sha256"] = compute_manifest_sha256(proto)
    return proto


def _render_calibration_grid(
    case_name: str,
    case: dict[str, Any],
    head_verts: np.ndarray,
    head_faces: np.ndarray,
    scalp_verts: np.ndarray,
    ear_mask_v: np.ndarray,
    consistency_rep: dict[str, Any],
    out_path: Path,
) -> dict[str, np.ndarray]:
    """Render visual camera calibration grid & return 2D projected ear pinna masks per view."""
    S = 384
    tiles = []
    ear_masks_2d: dict[str, np.ndarray] = {}

    for vname, vinfo in case["views"].items():
        cam = vinfo["camera"]
        W, H = int(cam["width"]), int(cam["height"])
        ref = cv2.resize(_load_rgb_u8(Path(vinfo["ref_rgb"])), (W, H), interpolation=cv2.INTER_AREA)
        K = _scale_K(cam, W, H)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)
        bd = np.load(vinfo["bare_depth"]).astype(np.float32) if vinfo.get("bare_depth") else None
        if bd is not None and bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)

        ear_2d = rasterize_mesh_region_mask(head_verts, head_faces, ear_mask_v, K, R, t, W, H, bare_depth=bd)
        ear_masks_2d[vname] = ear_2d

        vis = cv2.cvtColor(ref, cv2.COLOR_RGB2BGR).copy()
        # Overlay visible ear pinna in yellow tint
        em = ear_2d > 0.5
        vis[em] = (0.55 * vis[em] + 0.45 * np.array([0, 220, 255])).astype(np.uint8)

        # Project bare head silhouette outline (cyan dots) & canonical scalp points (green dots)
        uh, vh, zh = project_opencv_exact(head_verts[::6], K, R, t)
        ok_h = (zh > 0.05) & (uh >= 0) & (uh < W) & (vh >= 0) & (vh < H)
        for x, y in zip(uh[ok_h].astype(int), vh[ok_h].astype(int)):
            vis[y, x] = (255, 220, 60)

        us, vs, zs = project_opencv_exact(scalp_verts[::2], K, R, t)
        ok_s = (zs > 0.05) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        for x, y in zip(us[ok_s].astype(int), vs[ok_s].astype(int)):
            vis[y, x] = (60, 240, 80)

        # Draw world coordinate axes at cranial center (X=red, Y=green, Z=blue, 8cm long)
        hv_c = head_verts[head_verts[:, 2] >= float(head_verts[:, 2].max()) - 0.30]
        hc = 0.5 * (hv_c.min(axis=0) + hv_c.max(axis=0))
        axis_pts = np.stack([hc, hc + [0.08, 0, 0], hc + [0, 0.08, 0], hc + [0, 0, 0.08]], axis=0)
        ua, va, _ = project_opencv_exact(axis_pts, K, R, t)
        p0 = (int(round(ua[0])), int(round(va[0])))
        for idx, col in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 80, 0))):
            cv2.line(vis, p0, (int(round(ua[idx])), int(round(va[idx]))), col, 3, cv2.LINE_AA)

        tl = cv2.resize(vis, (S, S), interpolation=cv2.INTER_AREA)
        pv = consistency_rep["per_view"][vname]
        cv2.rectangle(tl, (0, 0), (S, 42), (18, 22, 28), -1)
        cv2.putText(tl, f"{vname} [{pv['status']} w={pv['view_weight']:.2f}]", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(tl, f"head={pv['head_containment']:.3f} sup={pv['multiview_hair_support']:.3f} unc={pv['mean_hair_uncertainty']:.3f}", (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 220, 255), 1, cv2.LINE_AA)
        tiles.append(tl)

    grid = np.hstack(tiles)
    hdr = np.full((38, grid.shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(
        hdr,
        f"Goal 01 Camera Calibration & Consistency Grid — {case_name} (Cyan=Head, Green=Scalp, Yellow=VisEar, RGB=Axes)",
        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 255), 1, cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, grid]))
    return ear_masks_2d


def _render_raw_mask_audit_sheet(
    title: str,
    view_names: list[str],
    case: dict[str, Any],
    pred_alpha_paths: dict[str, Path],
    ear_masks_2d: dict[str, np.ndarray],
    unc_masks: dict[str, np.ndarray],
    metrics_per_view: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Save visual raw mask audit: Row 1 = GT Hair/Skin/VisEar; Row 2 = TP/FP/FN + Skin Bleed (magenta); Row 3 = Uncertainty."""
    S = 320
    row1, row2, row3 = [], [], []
    for vname in view_names:
        vinfo = case["views"][vname]
        W, H = int(vinfo["camera"]["width"]), int(vinfo["camera"]["height"])
        ref = cv2.resize(_load_rgb_u8(Path(vinfo["ref_rgb"])), (W, H), interpolation=cv2.INTER_AREA)
        hm = _load_mask_f32(Path(vinfo["hair_mask"]), (H, W))
        sm = _load_mask_f32(Path(vinfo["skin_mask"]), (H, W))
        bd = np.load(vinfo["bare_depth"]).astype(np.float32) if vinfo.get("bare_depth") else None
        if bd is not None and bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        ear_2d = ear_masks_2d.get(vname)
        labels = compute_depth_aware_visible_labels(hm, sm, bd, ear_pinna_mask_2d=ear_2d)

        pa = _load_mask_f32(pred_alpha_paths[vname], (H, W))
        pb = pa > 0.35
        hb = labels["gt_hair"]
        vis_skin = labels["vis_nonhair_skin"]
        vis_ear = labels["vis_ear_nonhair"]

        # Row 1: GT semantic labels (Green=hair, Blue=vis_nonhair_skin, Yellow=vis_ear_nonhair)
        c1 = np.zeros((H, W, 3), np.uint8)
        c1[hb] = (60, 200, 90)
        c1[vis_skin] = (210, 130, 60)
        c1[vis_ear] = (0, 220, 255)
        t1 = cv2.resize(c1, (S, S), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t1, (0, 0), (S, 24), (16, 18, 24), -1)
        cv2.putText(t1, f"{vname} GT (skin={int(vis_skin.sum())}px)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 245, 255), 1, cv2.LINE_AA)
        row1.append(t1)

        # Row 2: Error breakdown (Green=TP, Blue=FN, Orange=FP_bg, Bright Magenta=FP_on_visible_skin!)
        c2 = (cv2.cvtColor(ref, cv2.COLOR_RGB2BGR) * 0.35).astype(np.uint8)
        c2[pb & hb] = (60, 210, 80)
        c2[(~pb) & hb] = (230, 120, 40)
        c2[pb & (~hb) & (~vis_skin)] = (40, 160, 255)
        c2[pb & vis_skin] = (255, 0, 255)
        t2 = cv2.resize(c2, (S, S), interpolation=cv2.INTER_AREA)
        m = metrics_per_view[vname]
        cv2.rectangle(t2, (0, 0), (S, 24), (16, 18, 24), -1)
        cv2.putText(
            t2,
            f"IoU={m['hair_iou']:.3f} SB={m['skin_bleed_pct']:.2f}% ({m['raw_counts']['vis_skin_fp']}/{m['raw_counts']['vis_skin_den']})",
            (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (245, 248, 255), 1, cv2.LINE_AA,
        )
        row2.append(t2)

        # Row 3: Uncertainty heatmap
        u = np.clip(unc_masks[vname] * 255.0, 0, 255).astype(np.uint8)
        u_col = cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)
        t3 = cv2.resize(u_col, (S, S), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t3, (0, 0), (S, 24), (16, 18, 24), -1)
        cw_iou = m.get("confidence_weighted", {}).get("conf_weighted_hair_iou", 0.0)
        cv2.putText(t3, f"Uncertainty | confIoU={cw_iou:.3f} dE00={m['delta_e_2000_med']:.2f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 248, 255), 1, cv2.LINE_AA)
        row3.append(t3)

    grid = np.vstack([np.hstack(row1), np.hstack(row2), np.hstack(row3)])
    hdr = np.full((38, grid.shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(hdr, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, grid]))


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write & verify frozen dev manifest and sealed protocol
    dev_manifest = _build_dev_manifest()
    val_res = validate_split_manifest(dev_manifest)
    if not val_res["valid"]:
        raise RuntimeError(f"Dev manifest failed leakage/hash validation: {val_res}")
    (MANIFEST_DIR / "dev_manifest.json").write_text(json.dumps(dev_manifest, indent=2), encoding="utf-8")

    sealed_proto = _build_sealed_protocol(dev_manifest)
    (MANIFEST_DIR / "sealed_protocol.json").write_text(json.dumps(sealed_proto, indent=2), encoding="utf-8")
    print(f"[Goal 01] Frozen manifests written | dev_sha256={dev_manifest['manifest_sha256'][:16]}", flush=True)

    # 2. Reference consistency + camera calibration grids + depth-aware ear masks
    ref_consistency: dict[str, Any] = {}
    ear_masks_by_case: dict[str, dict[str, np.ndarray]] = {}
    unc_by_case: dict[str, dict[str, np.ndarray]] = {}

    for cname, case in dev_manifest["cases"].items():
        hd = np.load(case["head_mesh_npz"])
        head_verts = hd["verts"] if "verts" in hd else hd["vertices"]
        head_faces = hd["faces"]
        sd = np.load(case["scalp_npz"], allow_pickle=True)
        scalp_verts = sd["scalp_verts_world"]
        ear_mask_v = sd["ear_pinna_mask"].astype(bool)

        views_in = []
        for vname, vinfo in case["views"].items():
            cam = vinfo["camera"]
            W, H = int(cam["width"]), int(cam["height"])
            hm = _load_mask_f32(Path(vinfo["hair_mask"]), (H, W))
            sm = _load_mask_f32(Path(vinfo["skin_mask"]), (H, W))
            fg = _load_mask_f32(Path(vinfo["fg_mask"]), (H, W)) if vinfo.get("fg_mask") else None
            bd = np.load(vinfo["bare_depth"]).astype(np.float32) if vinfo.get("bare_depth") else None
            if bd is not None and bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            views_in.append({
                "name": vname,
                "K": _scale_K(cam, W, H),
                "R": np.asarray(cam["R"], dtype=np.float64),
                "t": np.asarray(cam["t"], dtype=np.float64),
                "width": W,
                "height": H,
                "hair_mask": hm,
                "skin_mask": sm,
                "fg_mask": fg,
                "bare_depth": bd,
            })

        rep = validate_reference_consistency(views_in, head_verts, grid_res=64)
        unc_by_case[cname] = rep["uncertainty_masks"]
        unc_dir = DIAG_DIR / "uncertainty" / cname
        unc_dir.mkdir(parents=True, exist_ok=True)
        for vname, um in rep["uncertainty_masks"].items():
            np.save(str(unc_dir / f"uncertainty_{vname}.npy"), um.astype(np.float32))
        ref_consistency[cname] = {k: v for k, v in rep.items() if k != "uncertainty_masks"}

        ear_masks_by_case[cname] = _render_calibration_grid(
            cname, case, head_verts, head_faces, scalp_verts, ear_mask_v, rep,
            DIAG_DIR / f"{cname}_calibration_grid.png",
        )
        print(f"[Goal 01] Ref consistency {cname}: valid={rep['valid_views']} down={rep['downweighted_views']} rej={rep['rejected_views']}", flush=True)

    (DIAG_DIR / "ref_consistency_report.json").write_text(json.dumps(ref_consistency, indent=2), encoding="utf-8")

    # 3. Re-evaluate reproduced Goal 00 baseline runs with full CIEDE2000, depth-aware visible labels,
    #    exact raw-count bleed reconciliation, confidence-weighted metrics, and LOVO/LOQO fold summaries!
    reconciled_report: dict[str, Any] = {
        "manifest_sha256": dev_manifest["manifest_sha256"],
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "runs": {},
    }

    run_specs = [
        ("baseline_vela_iter5", "vela_iter5_4v"),
        ("baseline_thorbo_iter2", "thorbo_iter2_4v"),
        ("baseline_thorbo_v5_hair_beard", "thorbo_iter2_4v"),
    ]

    for run_dir_name, case_name in run_specs:
        rdir = BENCH_ROOT / "runs" / run_dir_name
        if not rdir.exists():
            print(f"[Goal 01] Skipping missing run dir {run_dir_name}", flush=True)
            continue
        case = dev_manifest["cases"][case_name]
        vnames = list(case["views"].keys())
        vweights = {vn: ref_consistency[case_name]["per_view"][vn]["view_weight"] for vn in vnames}
        run_out: dict[str, Any] = {"case": case_name, "tracks": {}}

        track_sources = {
            "cycles": (rdir / "02_track1_cycles", "track1_cycles_", "track1_cycles_mask_", ".png"),
            "gaussian": (rdir / "03_track2_gaussianhair", "track2_gaussianhair_", "track2_alpha_", ".npy"),
            "bishop": (rdir / "04_track3_hybrid", "track3_bishop_", "track3_alpha_", ".npy"),
        }

        for track, (tdir, rgb_pfx, alp_pfx, alp_ext) in track_sources.items():
            if not tdir.exists():
                continue
            pv_metrics: dict[str, dict[str, Any]] = {}
            alp_paths: dict[str, Path] = {}
            for vn in vnames:
                rgb_p = tdir / f"{rgb_pfx}{vn}.png"
                alp_p = tdir / f"{alp_pfx}{vn}{alp_ext}"
                if not (rgb_p.exists() and alp_p.exists()):
                    continue
                vinfo = case["views"][vn]
                W, H = int(vinfo["camera"]["width"]), int(vinfo["camera"]["height"])
                ref_rgb = cv2.resize(_load_rgb_u8(Path(vinfo["ref_rgb"])), (W, H), interpolation=cv2.INTER_AREA)
                hm = _load_mask_f32(Path(vinfo["hair_mask"]), (H, W))
                sm = _load_mask_f32(Path(vinfo["skin_mask"]), (H, W))
                fg = _load_mask_f32(Path(vinfo["fg_mask"]), (H, W)) if vinfo.get("fg_mask") else None
                bd = np.load(vinfo["bare_depth"]).astype(np.float32) if vinfo.get("bare_depth") else None
                if bd is not None and bd.shape[:2] != (H, W):
                    bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
                pred_rgb = _load_rgb_u8(rgb_p)
                pred_alp = _load_mask_f32(alp_p, (H, W))
                alp_paths[vn] = alp_p

                pv_metrics[vn] = evaluate_hair_view(
                    pred_rgb_u8=pred_rgb,
                    ref_rgb_u8=ref_rgb,
                    pred_alpha_f32=pred_alp,
                    gt_hair_mask=hm,
                    gt_skin_mask=sm,
                    gt_fg_mask=fg,
                    bare_depth=bd,
                    ear_pinna_mask_2d=ear_masks_by_case[case_name].get(vn),
                    uncertainty_mask=unc_by_case[case_name].get(vn),
                )

            if not pv_metrics:
                continue

            tv = [v for v in case["train_views"] if v in pv_metrics]
            dv = [v for v in case["dev_val_views"] if v in pv_metrics]
            agg_all = aggregate_hair_metrics(pv_metrics, view_weights=vweights)
            agg_train = aggregate_hair_metrics(pv_metrics, tv, view_weights=vweights) if tv else {}
            agg_dv = aggregate_hair_metrics(pv_metrics, dv, view_weights=vweights) if dv else {}

            # Assert exact raw-to-weighted bleed reconciliation!
            raw_sfp = sum(pv_metrics[v]["raw_counts"]["vis_skin_fp"] for v in pv_metrics)
            raw_sden = sum(pv_metrics[v]["raw_counts"]["vis_skin_den"] for v in pv_metrics)
            expected_wb = round(float(raw_sfp) / float(max(raw_sden, 1)) * 100.0, 3)
            assert abs(agg_all["skin_bleed_pixel_weighted_pct"] - expected_wb) < 1e-3

            # Compute LOVO and LOQO fold summaries from per-view metrics
            lovo_summary = {
                fname: aggregate_hair_metrics(pv_metrics, [v for v in f["eval"] if v in pv_metrics], view_weights=vweights)
                for fname, f in case["lovo_folds"].items()
            }
            loqo_summary = {
                fname: aggregate_hair_metrics(pv_metrics, [v for v in f["eval"] if v in pv_metrics], view_weights=vweights)
                for fname, f in case["loqo_folds"].items()
            }

            run_out["tracks"][track] = {
                "all_views": agg_all,
                "train_views": agg_train,
                "dev_val_views": agg_dv,
                "train_dev_val_iou_gap": round(float(agg_train["hair_iou_mean"] - agg_dv["hair_iou_mean"]), 4) if (agg_train and agg_dv) else None,
                "lovo_eval": lovo_summary,
                "loqo_eval": loqo_summary,
                "per_view": pv_metrics,
            }

            # Render visual raw mask audit for cycles & gaussian
            if track in ("cycles", "gaussian") and len(alp_paths) == len(vnames):
                _render_raw_mask_audit_sheet(
                    f"Goal 01 Raw Mask & Skin-Bleed Audit — {run_dir_name} ({track}) | Magenta=Visible Skin FP",
                    vnames, case, alp_paths, ear_masks_by_case[case_name], unc_by_case[case_name], pv_metrics,
                    DIAG_DIR / f"{run_dir_name}_{track}_raw_mask_audit.png",
                )

        reconciled_report["runs"][run_dir_name] = run_out

    (DIAG_DIR / "goal01_reconciled_metrics.json").write_text(json.dumps(reconciled_report, indent=2), encoding="utf-8")
    print(f"[Goal 01] Reconciled evaluation complete -> {DIAG_DIR / 'goal01_reconciled_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
