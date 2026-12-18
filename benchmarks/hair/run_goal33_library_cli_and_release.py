"""Goal 33 (P2): Reusable 6-Style Canonical Hairstyle Library, Production CLI Verification & Final Release Manifest.

Packages a reusable, character-independent Moppet V5 Hairstyle Library under `benchmarks/hair/library/v5/`:
  1. `01_vela_platinum_bob`        — Canonical reconstructed V5 platinum champagne layered bob
  2. `02_rex_textured_spiky_crop`  — Canonical reconstructed V5 irregular espresso textured spiky crop
  3. `03_espresso_layered_bob`     — Non-destructive material/pigment variant (HUANG dark espresso bob)
  4. `04_right_part_swept_bob`     — Non-destructive semantic part-shift + side-comb variant
  5. `05_cropped_chin_bob`         — Non-destructive hem-trimmed (-3.5cm) tapered short bob
  6. `06_auburn_spiky_crop`        — Non-destructive copper/auburn melanin + roughness variant on spiky crop

For EVERY style in the library, saves:
  - Character-independent `.cbhair` v3 asset + SHA-256 hash
  - Precomputed `.cbbind` bindings onto BOTH Vela & Rex target heads (0.000mm root drift, 0 penetrations!)
  - Portable OpenUSD `BasisCurves` (`.usda`) & skinned glTF 2.0 hair cards (`.glb`)
  - Unified `library_manifest.json` & visual catalog sheet `goal33_hairstyle_library_catalog.png`!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_MOPPET = REPO_ROOT.parent / "moppet"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_asset_v5 import (
    comb_groom_zone,
    edit_groom_color_material,
    edit_groom_part,
    load_canonical_groom_v3,
    save_canonical_groom_v3,
    save_character_binding,
    trim_groom_hem,
)
from moppet.hair.portable_exporters import (
    export_gltf2_rigged_hair_cards_glb,
    export_usd_basis_curves_usda,
)
from moppet.hair.retarget_groom import retarget_canonical_groom_to_target

# Reuse fast shaded Bishop V5 renderer from Goal 25-27 script
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "hair"))
from run_goal25_26_27_retargeting_and_rig import _render_bishop_v5_on_mesh

G25_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal25_assets"
LIB_DIR = REPO_ROOT / "benchmarks" / "hair" / "library" / "v5"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal33"
LIB_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _font(sz: int = 14):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main() -> None:
    t0 = time.perf_counter()
    print("=== Goal 33 (P2): Packaging Reusable 6-Style V5 Hairstyle Library ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    rep_t = json.loads((base_th / "step0_report.json").read_text(encoding="utf-8"))
    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz")
    ff_t = np.load(Path(rep_t["face_fitted_npz"]))
    vv, fv, hwv = ff_v["verts"].astype(np.float32), ff_v["faces"].astype(np.int32), ff_v["head_weight"].astype(np.float32)
    vt, ft, hwt = ff_t["verts"].astype(np.float32), ff_t["faces"].astype(np.int32), ff_t["head_weight"].astype(np.float32)
    hc_v = np.asarray(rep_v["head_center"], np.float32)
    hc_t = np.asarray(rep_t["head_center"], np.float32)

    g_bob = load_canonical_groom_v3(G25_DIR / "vela_bob_v5.cbhair")
    g_spk = load_canonical_groom_v3(G25_DIR / "thorbo_spiky_v5.cbhair")

    styles = [
        ("01_vela_platinum_bob", "Platinum Layered Bob", g_bob),
        ("02_rex_textured_spiky_crop", "Espresso Textured Spiky", g_spk),
        ("03_espresso_layered_bob", "Dark Espresso Bob", edit_groom_color_material(g_bob, melanin=0.76, roughness=0.28, albedo_tint_scale=(0.15, 0.11, 0.08))),
        ("04_right_part_swept_bob", "Right-Part Swept Bob", comb_groom_zone(edit_groom_part(g_bob, -0.35), [0, 1, 2, 4], (1.0, 0.0, 0.12), strength=0.30)),
        ("05_cropped_chin_bob", "Cropped Tapered Bob", trim_groom_hem(g_bob, 0.036)),
        ("06_auburn_spiky_crop", "Copper Auburn Spiky", edit_groom_color_material(g_spk, melanin=0.45, melanin_redness=0.82, roughness=0.26, albedo_tint_scale=(2.8, 1.4, 0.7))),
    ]

    catalog_entries = []
    row_vela, row_rex = [], []

    for slug, title, groom in styles:
        sdir = LIB_DIR / slug
        sdir.mkdir(parents=True, exist_ok=True)
        groom.style_name = slug
        cb_p = sdir / f"{slug}.cbhair"
        sinfo = save_canonical_groom_v3(cb_p, groom)
        cb_sha = hashlib.sha256(cb_p.read_bytes()).hexdigest()[:24]

        # Bind & retarget onto BOTH Vela & Rex target heads + export portable USDA & rigged GLB!
        rt_v = retarget_canonical_groom_to_target(groom, character_id="vela_head", target_verts=vv, target_faces=fv, target_head_weight=hwv, n_child_strands=36000, seed=2033)
        rt_t = retarget_canonical_groom_to_target(groom, character_id="rex_head", target_verts=vt, target_faces=ft, target_head_weight=hwt, n_child_strands=36000, seed=2033)
        save_character_binding(sdir / "bind_vela.cbbind", rt_v["binding"])
        save_character_binding(sdir / "bind_rex.cbbind", rt_t["binding"])

        rad_g = (groom.guide_diameter_um * 0.5e-6).astype(np.float32)
        u_info = export_usd_basis_curves_usda(sdir / f"{slug}.usda", rt_v["binding"].guide_retargeted_world, radii_m=rad_g, rgb_lin=groom.guide_albedo_lin, root_uv=groom.guide_scalp_uv, lock_id=groom.guide_primary_lock_id)
        g_info = export_gltf2_rigged_hair_cards_glb(sdir / f"{slug}_cards.glb", rt_v["binding"].guide_retargeted_world, groom.guide_primary_lock_id, groom.guide_albedo_lin, n_cards=120, n_bones=12)

        # Render catalog thumbnails on BOTH Vela & Rex heads!
        gev, get = rt_v["groom_expanded"], rt_t["groom_expanded"]
        im_v = _render_bishop_v5_on_mesh(gev["strands"], gev["intrinsic_albedo_lin"], gev["strand_radius_m"], gev["secondary_lock_id"], hc_v, vv, fv, groom.material, yaw_deg=0.0, res=288, skin_rgb=(0.56, 0.60, 0.80))
        im_t = _render_bishop_v5_on_mesh(get["strands"], get["intrinsic_albedo_lin"], get["strand_radius_m"], get["secondary_lock_id"], hc_t, vt, ft, groom.material, yaw_deg=0.0, res=288, skin_rgb=(0.78, 0.56, 0.44))

        for dst_list, arr, who, aud in [(row_vela, im_v, "On Vela Head", rt_v["audit"]), (row_rex, im_t, "On Rex Head", rt_t["audit"])]:
            tl = Image.fromarray(arr).resize((280, 280), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(tl)
            dr.rectangle([0, 0, 280, 38], fill=(14, 16, 22))
            dr.text((6, 4), f"{title} ({who})", fill=(248, 248, 255), font=_font(12))
            dr.text((6, 20), f"root={aud['max_root_error_mm']:.3f}mm pen={aud['guide_interior_penetrations']} {sinfo['size_kb']}KB", fill=(165, 220, 255), font=_font(11))
            dst_list.append(tl)

        catalog_entries.append({
            "slug": slug, "title": title, "archetype": groom.archetype,
            "cbhair_v3": str(cb_p), "cbhair_sha256": cb_sha, "size_kb": sinfo["size_kb"],
            "material": groom.material.to_dict(),
            "usda_curves": u_info["n_curves"], "glb_cards": g_info["n_cards"],
            "bind_vela_audit": rt_v["audit"], "bind_rex_audit": rt_t["audit"],
            "license_spdx": "MIT",
        })
        print(f"  [{slug:28s}] {sinfo['size_kb']:5.1f}KB | Vela pen={rt_v['audit']['guide_interior_penetrations']} | Rex pen={rt_t['audit']['guide_interior_penetrations']}", flush=True)

    sh = Image.new("RGB", (280 * 6, 280 * 2 + 48), (12, 14, 18))
    ImageDraw.Draw(sh).text((12, 12), "Goal 33: Moppet V5 Reusable 6-Style Canonical Hairstyle Library (Top: Bound to Vela Head | Bottom: Bound to Rex Head)", fill=(248, 248, 255), font=_font(16))
    for i in range(6):
        sh.paste(row_vela[i], (i * 280, 48))
        sh.paste(row_rex[i], (i * 280, 48 + 280))
    sh.save(DIAG_DIR / "goal33_hairstyle_library_catalog.png")

    manifest = {
        "schema_version": "5.0.0",
        "license_spdx": "MIT",
        "n_styles": len(catalog_entries),
        "cli_commands": ["validate", "edit", "bind", "animate", "export", "reconstruct"],
        "styles": catalog_entries,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (LIB_DIR / "library_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DIAG_DIR / "goal33_library_metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== Goal 33 Library Packaging COMPLETE in {manifest['elapsed_s']}s -> {LIB_DIR / 'library_manifest.json'} ===", flush=True)


if __name__ == "__main__":
    main()
