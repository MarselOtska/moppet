"""Multi-Engine Auto-Setup Script Generators (Blender 4/5, Unreal Engine 5, Unity URP/HDRP).

Consumes a canonical `character.moppet.json` sidecar and emits clean, self-contained,
syntax-valid importer scripts that wire digital-human skin/eye/hair/wardrobe shaders,
LOD groups, USD hair grooms, 22-bone collision proxies, and studio lighting automatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def _load_sidecar(sidecar_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(sidecar_or_path, Mapping):
        return dict(sidecar_or_path)
    return json.loads(Path(sidecar_or_path).read_text(encoding="utf-8"))


def generate_blender_autosetup(
    sidecar: Mapping[str, Any] | str | Path,
    *,
    glb_path: str | Path | None = None,
    sidecar_filename: str = "character.moppet.json",
    out_path: str | Path | None = None,
) -> str:
    """Generate a self-contained Blender 4/5 Python auto-setup script from a moppet sidecar."""
    sc = _load_sidecar(sidecar)
    char_name = str(sc.get("character_name", "character"))
    glb_posix = Path(glb_path).as_posix() if glb_path else f"{char_name}.glb"
    sidecar_json_lit = json.dumps(sidecar_filename)
    glb_lit = json.dumps(glb_posix)
    char_lit = json.dumps(char_name)

    script = f'''"""Auto-generated moppet Blender 4/5 Auto-Setup script for {char_name}.

Reads `character.moppet.json`, imports the character glTF (and optional `.usda` hair groom),
configures Principled BSDF chromatic SSS skin, 4-layer eye materials, dyeable hair controls,
wardrobe PBR materials, 22-bone physics collision proxy empties, and studio lighting/LUT.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
from mathutils import Vector

DEFAULT_CHARACTER_NAME = {char_lit}
DEFAULT_GLB_PATH = {glb_lit}
DEFAULT_SIDECAR_NAME = {sidecar_json_lit}


def _set_input(node, names, value):
    for n in names:
        sock = node.inputs.get(n)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def _configure_skin_material(mat, skin_cfg):
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    sss_w = float(skin_cfg.get("sss_strength", 0.38))
    falloff = skin_cfg.get("sss_falloff_rgb") or [0.85, 0.32, 0.25]
    rough = float(skin_cfg.get("cheek_roughness", 0.56))
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), sss_w)
    _set_input(bsdf, ("Subsurface Radius",), tuple(float(c) for c in falloff[:3]))
    _set_input(bsdf, ("Subsurface Scale",), 0.012)
    _set_input(bsdf, ("Roughness",), rough)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.14)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.32)


def _configure_eye_material(mat, mat_name_low, eye_cfg):
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    if "cornea" in mat_name_low:
        _set_input(bsdf, ("Roughness",), 0.02)
        _set_input(bsdf, ("Transmission Weight", "Transmission"), 0.96)
        _set_input(bsdf, ("IOR",), 1.376)
        _set_input(bsdf, ("Alpha",), 0.18)
    elif "eye_occlusion" in mat_name_low:
        _set_input(bsdf, ("Base Color",), (0.08, 0.05, 0.05, 1.0))
        _set_input(bsdf, ("Roughness",), 0.85)
        _set_input(bsdf, ("Alpha",), float(eye_cfg.get("eye_occlusion_opacity", 0.34)))
    elif "tearline" in mat_name_low:
        _set_input(bsdf, ("Base Color",), (0.96, 0.98, 1.0, 1.0))
        _set_input(bsdf, ("Roughness",), 0.04)
        _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.95)
        _set_input(bsdf, ("Alpha",), float(eye_cfg.get("tearline_opacity", 0.28)))
    elif "iris" in mat_name_low:
        iris = eye_cfg.get("iris_color") or [0.22, 0.44, 0.62]
        _set_input(bsdf, ("Base Color",), (float(iris[0]), float(iris[1]), float(iris[2]), 1.0))
        _set_input(bsdf, ("Roughness",), 0.16)


def _configure_hair_material(mat, hair_cfg):
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    root = hair_cfg.get("root_color") or [0.35, 0.30, 0.25]
    tip = hair_cfg.get("tip_color") or [0.86, 0.81, 0.74]
    blend = [0.4 * float(root[i]) + 0.6 * float(tip[i]) for i in range(3)]
    dye_a = hair_cfg.get("dye_color_a")
    dye_a_s = float(hair_cfg.get("dye_strength_a", 0.0))
    if dye_a and dye_a_s > 0.0:
        blend = [blend[i] * (1.0 - dye_a_s) + float(dye_a[i]) * dye_a_s for i in range(3)]
    dye_b = hair_cfg.get("dye_color_b")
    dye_b_s = float(hair_cfg.get("dye_strength_b", 0.0))
    if dye_b and dye_b_s > 0.0:
        blend = [blend[i] * (1.0 - dye_b_s) + float(dye_b[i]) * dye_b_s for i in range(3)]
    _set_input(bsdf, ("Base Color",), (blend[0], blend[1], blend[2], 1.0))
    _set_input(bsdf, ("Roughness",), float(hair_cfg.get("roughness", 0.36)))
    _set_input(bsdf, ("Anisotropic",), float(hair_cfg.get("anisotropy_strength", 0.65)))


def _build_collision_proxies(sidecar):
    caps = sidecar.get("physics", {{}}).get("collision_capsules", [])
    if not caps:
        return
    col = bpy.data.collections.get("MoppetCollisionProxies")
    if col is None:
        col = bpy.data.collections.new("MoppetCollisionProxies")
        bpy.context.scene.collection.children.link(col)
    for cap in caps:
        p0 = Vector(cap["p0"])
        p1 = Vector(cap["p1"])
        mid = 0.5 * (p0 + p1)
        emp = bpy.data.objects.new(f"COL_{{cap['bone_name']}}", None)
        emp.empty_display_type = "SPHERE"
        emp.empty_display_size = float(cap["radius_m"])
        emp.location = mid
        emp["moppet_capsule_p0"] = list(cap["p0"])
        emp["moppet_capsule_p1"] = list(cap["p1"])
        emp["moppet_capsule_radius_m"] = float(cap["radius_m"])
        col.objects.link(emp)


def _apply_stage_and_lut(sidecar):
    stage = sidecar.get("stage", {{}})
    lut = stage.get("lut_preset", {{}})
    scene = bpy.context.scene
    vs = scene.view_settings
    if lut.get("view_transform"):
        try:
            vs.view_transform = str(lut["view_transform"])
        except Exception:
            pass
    vs.exposure = float(lut.get("exposure", 0.0))
    vs.gamma = float(lut.get("gamma", 1.0))

    room = stage.get("light_room", {{}})
    for lspec in room.get("lights", []):
        ld = bpy.data.lights.new(f"CB_{{lspec['name']}}", type=str(lspec.get("type", "AREA")))
        ld.energy = float(lspec.get("energy", 20.0))
        if hasattr(ld, "size"):
            ld.size = float(lspec.get("size_m", 0.65))
        c = lspec.get("color_rgb", [1.0, 1.0, 1.0])
        ld.color = (float(c[0]), float(c[1]), float(c[2]))
        lo = bpy.data.objects.new(ld.name, ld)
        bpy.context.scene.collection.objects.link(lo)
        off = lspec.get("offset_m", [0.5, -0.8, 0.4])
        lo.location = Vector((float(off[0]), float(off[1]), float(off[2]) + 1.45))


def setup_moppet_character(sidecar_path: str | Path | None = None, glb_path: str | Path | None = None) -> dict:
    base_dir = Path(__file__).resolve().parent
    sc_path = Path(sidecar_path) if sidecar_path else (base_dir / DEFAULT_SIDECAR_NAME)
    sidecar = json.loads(sc_path.read_text(encoding="utf-8"))

    g_path = Path(glb_path) if glb_path else Path(DEFAULT_GLB_PATH)
    if not g_path.is_absolute():
        g_path = base_dir / g_path
    if g_path.exists():
        bpy.ops.import_scene.gltf(filepath=str(g_path))

    groom_usda = sidecar.get("hair_groom", {{}}).get("usda_path")
    if groom_usda and Path(groom_usda).exists():
        bpy.ops.wm.usd_import(filepath=str(groom_usda))

    shaders = sidecar.get("shaders", {{}})
    skin_cfg = shaders.get("skin", {{}})
    eye_cfg = shaders.get("eye", {{}})
    hair_cfg = shaders.get("hair", {{}})
    wardrobe_by_name = {{w.get("name", "").lower(): w for w in sidecar.get("wardrobe", [])}}

    for mat in bpy.data.materials:
        low = mat.name.lower()
        if any(k in low for k in ("skin", "body", "head", "face")):
            _configure_skin_material(mat, skin_cfg)
        elif any(k in low for k in ("cornea", "iris", "eye_occlusion", "tearline", "eye")):
            _configure_eye_material(mat, low, eye_cfg)
        elif "hair" in low:
            _configure_hair_material(mat, hair_cfg)
        elif low in wardrobe_by_name:
            w = wardrobe_by_name[low]
            mat.use_nodes = True
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                col = w.get("material_color", [0.2, 0.2, 0.22])
                _set_input(bsdf, ("Base Color",), (float(col[0]), float(col[1]), float(col[2]), 1.0))
                _set_input(bsdf, ("Roughness",), float(w.get("roughness", 0.72)))

    _build_collision_proxies(sidecar)
    _apply_stage_and_lut(sidecar)
    return {{"character_name": sidecar.get("character_name", DEFAULT_CHARACTER_NAME), "status": "ok"}}


if __name__ == "__main__":
    setup_moppet_character()
'''
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(script, encoding="utf-8")
    return script


def generate_ue5_autosetup(
    sidecar: Mapping[str, Any] | str | Path,
    *,
    glb_path: str | Path | None = None,
    sidecar_filename: str = "character.moppet.json",
    out_path: str | Path | None = None,
) -> str:
    """Generate a self-contained Unreal Engine 5 Python Auto-Setup script from a moppet sidecar."""
    sc = _load_sidecar(sidecar)
    char_name = str(sc.get("character_name", "character"))
    glb_posix = Path(glb_path).as_posix() if glb_path else f"{char_name}.glb"
    char_lit = json.dumps(char_name)
    glb_lit = json.dumps(glb_posix)
    sidecar_lit = json.dumps(sidecar_filename)

    script = f'''"""Auto-generated moppet Unreal Engine 5 Python Auto-Setup script for {char_name}.

Run inside UE5 Python Editor (`Tools -> Execute Python Script`) to import the character mesh,
configure Material Instances (Digital Human Skin/Eye/Hair/Wardrobe), bind LOD0-LOD3 budgets,
and import the Ogawa Alembic `.abc` (or fallback OpenUSD `.usda`) GroomAsset.

Required UE5 plugins for native Alembic GroomAsset import:
  - `HairStrands` (Enabled: true)
  - `AlembicHairImporter` (Enabled: true — note: EnabledByDefault is false in UE 5.9; without
    it, `.abc` falls back to `AlembicImportFactory` StaticMesh instead of `UHairStrandsFactory`!)
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    import unreal  # type: ignore
except ImportError:
    unreal = None

CHARACTER_NAME = {char_lit}
DEFAULT_GLB_PATH = {glb_lit}
DEFAULT_SIDECAR_NAME = {sidecar_lit}


def _set_vector_param(mi, name: str, rgb) -> None:
    if unreal is None or mi is None or not rgb:
        return
    lin = unreal.LinearColor(float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    unreal.MaterialEditingLibrary.set_material_instance_vector_parameter_value(mi, name, lin)


def _set_scalar_param(mi, name: str, val: float) -> None:
    if unreal is None or mi is None:
        return
    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mi, name, float(val))


def build_import_plan(sidecar_path: str | Path, content_root: str = "/Game/Characters") -> dict:
    sc_path = Path(sidecar_path).resolve()
    sidecar = json.loads(sc_path.read_text(encoding="utf-8"))
    char_name = str(sidecar.get("character_name", CHARACTER_NAME))
    dest = f"{{content_root}}/{{char_name}}"
    hg = sidecar.get("hair_groom", {{}})
    abc_p = hg.get("abc_path")
    usda_p = hg.get("usda_path")
    if not abc_p and usda_p:
        cand_abc = Path(usda_p).with_suffix(".abc")
        if cand_abc.exists():
            abc_p = str(cand_abc)
    return {{
        "character_name": char_name,
        "destination_path": dest,
        "target_role": sidecar.get("target_role", "hero"),
        "lods": sidecar.get("lods", {{}}),
        "shaders": sidecar.get("shaders", {{}}),
        "groom_abc_path": abc_p,
        "groom_usda_path": usda_p,
        "capsule_count": len(sidecar.get("physics", {{}}).get("collision_capsules", [])),
    }}


def run_ue5_autosetup(
    sidecar_path: str | Path | None = None,
    glb_path: str | Path | None = None,
    content_root: str = "/Game/Characters",
) -> dict:
    base_dir = Path(__file__).resolve().parent
    if sidecar_path:
        sc_path = Path(sidecar_path)
    elif (base_dir / DEFAULT_SIDECAR_NAME).exists():
        sc_path = base_dir / DEFAULT_SIDECAR_NAME
    else:
        sc_path = base_dir.parent / DEFAULT_SIDECAR_NAME
    plan = build_import_plan(sc_path, content_root=content_root)
    if unreal is None:
        return {{"status": "dry_run_outside_ue5", "plan": plan}}

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    dest = plan["destination_path"]
    tasks = []

    g_path = Path(glb_path) if glb_path else Path(DEFAULT_GLB_PATH)
    if not g_path.is_absolute():
        g_path = base_dir / g_path
    if g_path.exists():
        mesh_task = unreal.AssetImportTask()
        mesh_task.filename = str(g_path)
        mesh_task.destination_path = dest
        mesh_task.automated = True
        mesh_task.replace_existing = True
        mesh_task.save = True
        tasks.append(mesh_task)

    groom_src = plan.get("groom_abc_path") or plan.get("groom_usda_path")
    if groom_src and Path(groom_src).exists():
        groom_task = unreal.AssetImportTask()
        groom_task.filename = str(groom_src)
        groom_task.destination_path = f"{{dest}}/Groom"
        groom_task.automated = True
        groom_task.replace_existing = True
        groom_task.save = True
        if hasattr(unreal, "GroomImportOptions"):
            groom_task.options = unreal.GroomImportOptions()
        else:
            unreal.log_warning(
                "[moppet] GroomImportOptions unavailable: enable both 'HairStrands' and "
                "'AlembicHairImporter' plugins in your .uproject for native GroomAsset import."
            )
        tasks.append(groom_task)

    if tasks:
        asset_tools.import_asset_tasks(tasks)

    # Wire Material Instance parameters from sidecar
    shaders = plan.get("shaders", {{}})
    skin_cfg = shaders.get("skin", {{}})
    hair_cfg = shaders.get("hair", {{}})
    for asset_path in unreal.EditorAssetLibrary.list_assets(dest, recursive=True):
        obj = unreal.EditorAssetLibrary.load_asset(asset_path)
        if not isinstance(obj, unreal.MaterialInstanceConstant):
            continue
        low = obj.get_name().lower()
        if "skin" in low or "head" in low:
            _set_scalar_param(obj, "SSS_Strength", float(skin_cfg.get("sss_strength", 0.38)))
            _set_vector_param(obj, "SSS_FalloffRGB", skin_cfg.get("sss_falloff_rgb"))
            _set_scalar_param(obj, "TZoneRoughness", float(skin_cfg.get("tzone_roughness", 0.44)))
            _set_scalar_param(obj, "CheekRoughness", float(skin_cfg.get("cheek_roughness", 0.58)))
            _set_scalar_param(obj, "WrinkleStrength", float(skin_cfg.get("wrinkle_strength", 0.65)))
        elif "hair" in low:
            _set_scalar_param(obj, "BaseColorMapStrength", float(hair_cfg.get("base_color_map_strength", 1.0)))
            _set_vector_param(obj, "RootColor", hair_cfg.get("root_color"))
            _set_vector_param(obj, "TipColor", hair_cfg.get("tip_color"))
            _set_vector_param(obj, "DyeColorA", hair_cfg.get("dye_color_a"))
            _set_scalar_param(obj, "DyeStrengthA", float(hair_cfg.get("dye_strength_a", 0.0)))
            _set_vector_param(obj, "DyeColorB", hair_cfg.get("dye_color_b"))
            _set_scalar_param(obj, "DyeStrengthB", float(hair_cfg.get("dye_strength_b", 0.0)))
            _set_scalar_param(obj, "Roughness", float(hair_cfg.get("roughness", 0.36)))
        unreal.EditorAssetLibrary.save_loaded_asset(obj)

    unreal.log(f"[moppet] UE5 Auto-Setup completed for {{plan['character_name']}} ({{plan['capsule_count']}} capsules)")
    return {{"status": "ok", "plan": plan}}


if __name__ == "__main__":
    run_ue5_autosetup()
'''
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(script, encoding="utf-8")
    return script


def generate_unity_autosetup(
    sidecar: Mapping[str, Any] | str | Path,
    *,
    glb_path: str | Path | None = None,
    sidecar_filename: str = "character.moppet.json",
    out_path: str | Path | None = None,
) -> str:
    """Generate a Unity URP/HDRP `AssetPostprocessor` C# Auto-Setup script from a moppet sidecar."""
    sc = _load_sidecar(sidecar)
    char_name = str(sc.get("character_name", "character")).replace('"', "")
    sc_name = sidecar_filename.replace('"', "")
    role = str(sc.get("target_role", "hero")).replace('"', "")

    script = f'''// Auto-generated moppet Unity URP/HDRP Auto-Setup AssetPostprocessor for {char_name} (role: {role})
// Place inside Assets/Editor/MoppetAutoSetup.cs alongside {sc_name}.
using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace Moppet.Editor
{{
    [Serializable]
    internal class MoppetSkinParams
    {{
        public float sss_strength = 0.38f;
        public float[] sss_falloff_rgb = new float[] {{ 0.85f, 0.32f, 0.25f }};
        public float cheek_roughness = 0.58f;
        public float tzone_roughness = 0.44f;
        public float wrinkle_strength = 0.65f;
    }}

    [Serializable]
    internal class MoppetEyeParams
    {{
        public float eye_occlusion_opacity = 0.34f;
        public float tearline_opacity = 0.28f;
        public float[] iris_color = new float[] {{ 0.22f, 0.44f, 0.62f }};
    }}

    [Serializable]
    internal class MoppetHairParams
    {{
        public float base_color_map_strength = 1.0f;
        public float[] root_color = new float[] {{ 0.35f, 0.30f, 0.25f }};
        public float[] tip_color = new float[] {{ 0.86f, 0.81f, 0.74f }};
        public float[] dye_color_a = new float[] {{ 0.0f, 0.0f, 0.0f }};
        public float dye_strength_a = 0.0f;
        public float[] dye_color_b = new float[] {{ 0.0f, 0.0f, 0.0f }};
        public float dye_strength_b = 0.0f;
        public float roughness = 0.36f;
    }}

    [Serializable]
    internal class MoppetShadersBlock
    {{
        public MoppetSkinParams skin = new MoppetSkinParams();
        public MoppetEyeParams eye = new MoppetEyeParams();
        public MoppetHairParams hair = new MoppetHairParams();
    }}

    [Serializable]
    internal class MoppetCapsuleSpec
    {{
        public string bone_name = "";
        public float[] p0 = new float[3];
        public float[] p1 = new float[3];
        public float radius_m = 0.05f;
    }}

    [Serializable]
    internal class MoppetPhysicsBlock
    {{
        public MoppetCapsuleSpec[] collision_capsules = new MoppetCapsuleSpec[0];
    }}

    [Serializable]
    internal class MoppetSidecar
    {{
        public string character_name = "{char_name}";
        public string target_role = "{role}";
        public MoppetShadersBlock shaders = new MoppetShadersBlock();
        public MoppetPhysicsBlock physics = new MoppetPhysicsBlock();
    }}

    public class MoppetAutoSetup : AssetPostprocessor
    {{
        private const string SidecarFilename = "{sc_name}";

        private static Color ToColor(float[] rgb, Color fallback)
        {{
            if (rgb == null || rgb.Length < 3) return fallback;
            return new Color(rgb[0], rgb[1], rgb[2], 1.0f);
        }}

        private void OnPostprocessModel(GameObject root)
        {{
            string dir = Path.GetDirectoryName(assetPath);
            if (string.IsNullOrEmpty(dir)) return;
            string sidecarPath = Path.Combine(dir, SidecarFilename);
            if (!File.Exists(sidecarPath)) return;

            MoppetSidecar sidecar = JsonUtility.FromJson<MoppetSidecar>(File.ReadAllText(sidecarPath));
            if (sidecar == null) return;

            Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
            foreach (Renderer r in renderers)
            {{
                foreach (Material mat in r.sharedMaterials)
                {{
                    if (mat == null) continue;
                    string low = mat.name.ToLowerInvariant();
                    if (low.Contains("skin") || low.Contains("head") || low.Contains("body"))
                    {{
                        if (mat.HasProperty("_SubsurfaceColor"))
                            mat.SetColor("_SubsurfaceColor", ToColor(sidecar.shaders.skin.sss_falloff_rgb, Color.red));
                        if (mat.HasProperty("_Smoothness"))
                            mat.SetFloat("_Smoothness", Mathf.Clamp01(1.0f - sidecar.shaders.skin.cheek_roughness));
                        if (mat.HasProperty("_WrinkleStrength"))
                            mat.SetFloat("_WrinkleStrength", sidecar.shaders.skin.wrinkle_strength);
                    }}
                    else if (low.Contains("hair"))
                    {{
                        if (mat.HasProperty("_RootColor"))
                            mat.SetColor("_RootColor", ToColor(sidecar.shaders.hair.root_color, Color.black));
                        if (mat.HasProperty("_TipColor"))
                            mat.SetColor("_TipColor", ToColor(sidecar.shaders.hair.tip_color, Color.white));
                        if (mat.HasProperty("_DyeColorA"))
                            mat.SetColor("_DyeColorA", ToColor(sidecar.shaders.hair.dye_color_a, Color.white));
                        if (mat.HasProperty("_DyeStrengthA"))
                            mat.SetFloat("_DyeStrengthA", sidecar.shaders.hair.dye_strength_a);
                        if (mat.HasProperty("_Smoothness"))
                            mat.SetFloat("_Smoothness", Mathf.Clamp01(1.0f - sidecar.shaders.hair.roughness));
                    }}
                    else if (low.Contains("iris"))
                    {{
                        if (mat.HasProperty("_BaseColor"))
                            mat.SetColor("_BaseColor", ToColor(sidecar.shaders.eye.iris_color, Color.blue));
                    }}
                }}
            }}

            if (sidecar.physics != null && sidecar.physics.collision_capsules != null)
            {{
                Transform[] bones = root.GetComponentsInChildren<Transform>(true);
                foreach (MoppetCapsuleSpec cap in sidecar.physics.collision_capsules)
                {{
                    if (string.IsNullOrEmpty(cap.bone_name)) continue;
                    foreach (Transform t in bones)
                    {{
                        if (!t.name.Equals(cap.bone_name, StringComparison.OrdinalIgnoreCase)) continue;
                        CapsuleCollider col = t.gameObject.GetComponent<CapsuleCollider>();
                        if (col == null) col = t.gameObject.AddComponent<CapsuleCollider>();
                        col.radius = Mathf.Max(0.01f, cap.radius_m);
                        if (cap.p0 != null && cap.p1 != null && cap.p0.Length == 3 && cap.p1.Length == 3)
                        {{
                            Vector3 a = new Vector3(cap.p0[0], cap.p0[1], cap.p0[2]);
                            Vector3 b = new Vector3(cap.p1[0], cap.p1[1], cap.p1[2]);
                            col.height = Mathf.Max(col.radius * 2.0f, Vector3.Distance(a, b) + col.radius * 2.0f);
                        }}
                        break;
                    }}
                }}
            }}

            Debug.Log("[moppet] Unity Auto-Setup applied for " + sidecar.character_name + " (" + sidecar.target_role + ")");
        }}
    }}
}}
'''
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(script, encoding="utf-8")
    return script


def generate_ue5_metahuman_conform(
    sidecar: Mapping[str, Any] | str | Path,
    *,
    glb_path: str | Path | None = None,
    portrait_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> str:
    """Generate a UE 5.9 MetaHumanCharacter Conform-from-Custom-Mesh + DNA Export Python script."""
    sc = _load_sidecar(sidecar)
    char_name = str(sc.get("character_name", "character"))
    safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in char_name) or "character"
    glb_lit = json.dumps(Path(glb_path).as_posix() if glb_path else f"{char_name}.glb")
    portrait_lit = json.dumps(Path(portrait_path).as_posix() if portrait_path else "")

    script = f'''"""Auto-generated moppet UE 5.9 MetaHumanCharacter Conform & DNA Export script for {char_name}.

Requires Unreal Engine 5.6+ / 5.9 with `MetaHumanCharacter` and `PythonScriptPlugin` enabled.
Conforms a native `unreal.MetaHumanCharacter` asset to the imported moppet character mesh
using optional 2D facial contour tracking on a reference portrait, exports posed RigLogic DNA,
and commits the canonical MetaHuman A-pose.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    import unreal  # type: ignore
except ImportError:
    unreal = None

CHARACTER_NAME = {json.dumps(char_name)}
SAFE_NAME = {json.dumps(safe_name)}
DEFAULT_MESH_FILE = {glb_lit}
DEFAULT_PORTRAIT_FILE = {portrait_lit}


def run_ue5_metahuman_conform(
    target_mesh_asset_path: str | None = None,
    portrait_image_path: str | Path | None = None,
    output_package_path: str = "/Game/Characters/MetaHumans",
    dna_external_dir: str | Path | None = None,
    camera_location: tuple[float, float, float] = (0.0, 100.0, 165.0),
    camera_rotation: tuple[float, float, float] = (0.0, -90.0, 0.0),
    camera_fov_deg: float = 40.0,
) -> dict:
    """Conform a UE 5.9 `MetaHumanCharacter` to a moppet mesh and export posed DNA."""
    if unreal is None:
        return {{
            "status": "dry_run_outside_ue5",
            "character_name": CHARACTER_NAME,
            "output_package_path": output_package_path,
        }}
    if not hasattr(unreal, "MetaHumanCharacterEditorSubsystem"):
        return {{"status": "plugin_missing", "missing": "MetaHumanCharacter"}}

    mh_sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    mesh_path = target_mesh_asset_path or f"/Game/Characters/{{CHARACTER_NAME}}/{{SAFE_NAME}}"
    target_mesh = unreal.load_asset(mesh_path)
    if target_mesh is None:
        raise RuntimeError(f"Target mesh asset not found in Unreal Content Browser: {{mesh_path}}")

    body_vertices, body_indices, *_ = mh_sub.get_mesh_data_for_conforming(target_mesh)
    report: dict = {{
        "character_name": CHARACTER_NAME,
        "target_mesh": mesh_path,
        "target_verts": int(len(body_vertices)),
        "target_tris": int(len(body_indices) // 3),
        "face_curves_detected": 0,
    }}

    curve_tracking = None
    image_size = None
    p_img = Path(portrait_image_path) if portrait_image_path else (Path(DEFAULT_PORTRAIT_FILE) if DEFAULT_PORTRAIT_FILE else None)
    if p_img and p_img.is_file():
        image_size, pixels = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(str(p_img))
        if image_size.x > 0 and image_size.y > 0:
            res = mh_sub.track_face_landmarks_from_image(pixels, image_size.x, image_size.y)
            if isinstance(res, tuple) and len(res) == 1:
                res = res[0]
            if res and hasattr(res, "items"):
                curve_tracking = res
                report["face_curves_detected"] = int(len(curve_tracking))

    asset_name = f"MHC_{{SAFE_NAME}}"
    asset_path = f"{{output_package_path}}/{{asset_name}}"
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        unreal.EditorAssetLibrary.delete_asset(asset_path)

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    character = asset_tools.create_asset(
        asset_name=asset_name,
        package_path=output_package_path,
        asset_class=unreal.MetaHumanCharacter,
        factory=unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew),
    )
    if character is None or not mh_sub.try_add_object_to_edit(character):
        raise RuntimeError(f"Failed to create/lock MetaHumanCharacter asset at {{asset_path}}")

    ok = False
    try:
        conform_params = unreal.ConformTargetParams()
        conform_params.conform_target_mesh.target_parts_type = unreal.TargetPartsType.COMBINED
        conform_params.conform_target_mesh.body_vertices = body_vertices
        conform_params.conform_target_mesh.body_vertex_indices = body_indices
        conform_params.estimate_body_joints_from_mesh = True
        conform_params.auto_solve = True
        conform_params.body_conform_solve_settings.pipeline_name = "combined"

        if curve_tracking is not None and image_size is not None:
            view_info = unreal.MinimalViewInfo()
            view_info.location = unreal.Vector(*camera_location)
            view_info.rotation = unreal.Rotator(pitch=camera_rotation[0], yaw=camera_rotation[1], roll=camera_rotation[2])
            view_info.fov = float(camera_fov_deg)
            view_info.aspect_ratio = float(image_size.x) / float(image_size.y)
            view_info.projection_mode = unreal.CameraProjectionMode.PERSPECTIVE
            conform_params.curve_tracking_points = curve_tracking
            conform_params.camera_view_info = view_info
            conform_params.image_size = image_size

        tkey = unreal.MetaHumanCharacterTargetMeshKey()
        tkey.combined_mesh = target_mesh
        ok = bool(mh_sub.conform_to_target_meshes(character, tkey, conform_params))
        report["conform_succeeded"] = ok
        if ok:
            dna_params = unreal.MetaHumanPosedDNAExportParams()
            dna_params.target_mesh_key = tkey
            dna_params.project_path = output_package_path
            dna_params.asset_name = f"{{SAFE_NAME}}_PosedDNA"
            dna_params.overwrite_existing_assets = True
            if dna_external_dir:
                dna_params.external_path = str(Path(dna_external_dir))
            unreal.MetaHumanCharacterExportBlueprintLibrary.export_posed_dna(character, dna_params)
            mh_sub.commit_posed_state_as_a_pose(character, tkey)
            unreal.EditorAssetLibrary.save_asset(asset_path, only_if_is_dirty=True)
            report["asset_path"] = asset_path
    finally:
        if mh_sub.is_object_added_for_editing(character):
            mh_sub.remove_object_to_edit(character)

    report["status"] = "ok" if ok else "conform_failed"
    return report


if __name__ == "__main__":
    print(json.dumps(run_ue5_metahuman_conform(), indent=2))
'''
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(script, encoding="utf-8")
    return script


def generate_all_autosetup_scripts(
    sidecar_or_path: Mapping[str, Any] | str | Path,
    out_dir: str | Path,
    *,
    glb_path: str | Path | None = None,
    sidecar_filename: str = "character.moppet.json",
) -> dict[str, Path]:
    """Generate Blender 4/5, UE5, UE5.9 MetaHuman Conform, and Unity URP/HDRP auto-setup scripts."""
    sc = _load_sidecar(sidecar_or_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    blender_p = out / "autosetup_blender.py"
    ue5_p = out / "autosetup_ue5.py"
    ue5_mh_p = out / "metahuman_conform_ue5.py"
    unity_p = out / "MoppetAutoSetup.cs"

    generate_blender_autosetup(sc, glb_path=glb_path, sidecar_filename=sidecar_filename, out_path=blender_p)
    generate_ue5_autosetup(sc, glb_path=glb_path, sidecar_filename=sidecar_filename, out_path=ue5_p)
    generate_ue5_metahuman_conform(sc, glb_path=glb_path, out_path=ue5_mh_p)
    generate_unity_autosetup(sc, glb_path=glb_path, sidecar_filename=sidecar_filename, out_path=unity_p)

    return {
        "blender": blender_p,
        "ue5": ue5_p,
        "ue5_metahuman": ue5_mh_p,
        "unity": unity_p,
    }
