"""R00 baseline diagnostic inspector: GLB meshes/materials/samplers, Vitruvian mouth/L3 inventory, and skin_bake audit."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect_glb(glb_path: Path) -> dict:
    b = glb_path.read_bytes()
    jlen = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20 : 20 + jlen].decode("utf-8"))
    meshes = []
    for i, m in enumerate(g.get("meshes", [])):
        prims = []
        for pr in m.get("primitives", []):
            prims.append({
                "material": pr.get("material"),
                "morph_targets": len(pr.get("targets", [])),
                "has_normal": "NORMAL" in pr.get("attributes", {}),
                "has_tangent": "TANGENT" in pr.get("attributes", {}),
                "has_uv0": "TEXCOORD_0" in pr.get("attributes", {}),
                "has_joints": "JOINTS_0" in pr.get("attributes", {}),
            })
        meshes.append({"index": i, "name": m.get("name"), "primitives": prims})

    materials = []
    for i, m in enumerate(g.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        ex = m.get("extras", {}).get("moppet", {})
        materials.append({
            "index": i,
            "name": m.get("name"),
            "alphaMode": m.get("alphaMode", "OPAQUE"),
            "alphaCutoff": m.get("alphaCutoff"),
            "doubleSided": m.get("doubleSided", False),
            "baseColorFactor": pbr.get("baseColorFactor"),
            "metallicFactor": pbr.get("metallicFactor"),
            "roughnessFactor": pbr.get("roughnessFactor"),
            "baseColorTexture": pbr.get("baseColorTexture"),
            "metallicRoughnessTexture": pbr.get("metallicRoughnessTexture"),
            "normalTexture": m.get("normalTexture"),
            "emissiveTexture": m.get("emissiveTexture"),
            "shader": ex.get("shader"),
            "aux_texture_indices": ex.get("aux_texture_indices"),
            "cfg_keys": sorted(list(ex.keys())),
        })
    return {
        "glb_path": str(glb_path),
        "sha256": hashlib.sha256(b).hexdigest(),
        "size_mb": round(len(b) / (1024 * 1024), 3),
        "mesh_count": len(meshes),
        "material_count": len(materials),
        "texture_count": len(g.get("textures", [])),
        "image_count": len(g.get("images", [])),
        "meshes": meshes,
        "materials": materials,
    }


def main() -> None:
    glb = ROOT / "quality/aaa2027/golden-assets/rex_thorbo_aaa2027/runtime/hero_lod0.glb"
    info = inspect_glb(glb)
    print(json.dumps(info, indent=2))

    l3_dir = ROOT / ".cache/vitruvian_cc0/morphs/L3"
    if l3_dir.exists():
        stems = sorted(p.stem for p in l3_dir.glob("*.npz"))
        print(f"\n=== VITRUVIAN L3 MORPHS ({len(stems)}) ===")
        for i in range(0, len(stems), 6):
            print("  " + ", ".join(stems[i : i + 6]))

    # Check Rex 00_ingest / 02_fit / 03_skin reports
    rex_dir = ROOT / "quality/aaa2027/golden-assets/rex_thorbo_aaa2027"
    for rel in ("03_skin/skin_bake_report.json", "02_fit/cameras.json", "00_ingest/audit.json"):
        fp = rex_dir / rel
        if fp.exists():
            d = json.loads(fp.read_text(encoding="utf-8"))
            if rel.endswith("cameras.json"):
                print(f"\n=== {rel} ===")
                for k, v in d.items():
                    print(f"  {k}: kind={v.get('kind')} method={v.get('method')} iid_alb={bool(v.get('iid_albedo_path'))} iid_rgh={bool(v.get('iid_roughness_path'))}")
            elif rel.endswith("skin_bake_report.json"):
                print(f"\n=== {rel} ===")
                print(json.dumps({k: v for k, v in d.items() if k != "mask_refine"}, indent=2))
                print("  mask_refine:", d.get("mask_refine"))


if __name__ == "__main__":
    main()
