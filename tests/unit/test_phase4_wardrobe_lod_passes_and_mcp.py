"""Phase 4 unit tests: Wardrobe Engine, 22-Bone Physics Colliders, Role LOD0-LOD3 Baker,
Multi-Engine Auto-Setup, OpenUSD Hair Groom, Multi-Pass ControlNet Renderer,
`moppet-mcp` v2 with Snapshot Undo/Redo, Multi-Species 4-Tier Registry, and Rust-vs-NumPy Parity.
"""

from __future__ import annotations

import asyncio
import json
import py_compile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from moppet.base.species_registry import DEFAULT_SPECIES_REGISTRY, SpeciesRegistry
from moppet.core.mesh_io import compute_vertex_normals
from moppet.eval.render_passes import (
    COCO18_JOINT_NAMES,
    RENDER_PASS_KINDS,
    default_turnaround_cameras,
    render_multipass_cpu,
)
from moppet.export.engine_autosetup import generate_all_autosetup_scripts
from moppet.export.lod_baker import (
    ROLE_TRIANGLE_BUDGETS,
    bake_lod_chain,
    bake_role_lods,
    export_hair_groom_usda,
    write_moppet_sidecar,
)
from moppet import mcp_server
from moppet.pipeline import MoppetProject
from moppet.rig.collision_shapes import (
    CALIBRATION_POSES,
    CHECKING_POSES,
    COLLISION_BONES_22,
    PHYSICS_SOFT_PRESETS,
    CapsuleCollider,
    fit_collision_capsules_from_mesh,
)
from moppet.wardrobe.conform import (
    GarmentSlot,
    bind_garment_cage,
    conform_wardrobe_stack,
    measure_surface_penetration,
)
from moppet.wardrobe.cull_body import build_protected_body_mask, cull_occluded_body_faces
from moppet.wardrobe.rust_ops import (
    bary_cage_conform,
    cull_hidden_body_faces,
    decimate_mesh_qem,
    has_wardrobe_lod_rust_ops,
    layer_collision_pushout,
    transfer_skin_weights,
)
from moppet.wardrobe.starter_wardrobe import (
    VELA_MARR_NEWS_OUTFIT_1_PALETTE,
    build_bodysuit_turnaround,
    build_boots,
    build_tailored_suit_blazer_trousers,
    build_trousers,
    build_tshirt,
)
from moppet.wardrobe.transfer_weights import transfer_garment_skin_weights


# ---------------------------------------------------------------------------
# Deterministic Synthetic Test Fixtures
# ---------------------------------------------------------------------------


def _make_humanoid_mesh(n_lat: int = 36, n_lon: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a clean manifold Z-up humanoid mesh (0..1.72 m) with anatomical torso/hip/neck/head profile + UVs."""
    height = 1.72
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []

    def radii(zf: float) -> tuple[float, float]:
        if zf > 0.875:
            t = (zf - 0.875) / 0.125
            r = 0.090 * np.sqrt(max(0.015, 1.0 - (2.0 * t - 1.0) ** 2))
            return r * 0.84, r * 1.02
        if zf > 0.82:
            return 0.056, 0.054
        if zf > 0.58:
            t = (zf - 0.58) / 0.24
            rx = 0.130 + 0.075 * np.sin(min(1.0, t * 1.15) * np.pi * 0.5)
            ry = 0.095 + 0.028 * np.sin(t * np.pi * 0.7)
            return rx, ry
        if zf > 0.44:
            t = (zf - 0.44) / 0.14
            rx = 0.160 - 0.030 * t
            ry = 0.108 - 0.013 * t
            return rx, ry
        t = zf / 0.44
        rx = 0.088 + 0.068 * t
        ry = 0.078 + 0.028 * t
        return rx, ry

    verts.append([0.0, 0.0, height])
    uvs.append([0.5, 1.0])
    for i in range(1, n_lat):
        zf = 1.0 - (i / float(n_lat))
        z = zf * height
        rx, ry = radii(zf)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / float(n_lon)
            verts.append([rx * np.cos(phi), ry * np.sin(phi), z])
            uvs.append([j / float(n_lon), zf])
    bottom_idx = len(verts)
    verts.append([0.0, 0.0, 0.0])
    uvs.append([0.5, 0.0])

    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    last_r = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([last_r + j, bottom_idx, last_r + (j + 1) % n_lon])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(uvs, dtype=np.float32),
    )


def _deform_body_wider_hips_taller_torso(verts: np.ndarray) -> np.ndarray:
    """Deform body: +18% wider hips around z=0.85 m and +6% taller torso stretch."""
    v = verts.astype(np.float64).copy()
    zf = v[:, 2] / max(float(v[:, 2].max()), 1e-4)
    hip_bell = np.exp(-((zf - 0.50) / 0.12) ** 2)
    v[:, 0] *= 1.0 + 0.18 * hip_bell
    v[:, 1] *= 1.0 + 0.12 * hip_bell
    # Stretch torso smoothly above waist
    v[:, 2] += 0.06 * np.clip((zf - 0.45) / 0.40, 0.0, 1.0)
    return v.astype(np.float32)


def _make_body_skin_weights(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize smooth normalized 4-bone skin weights along body height (5 bones: legs..head)."""
    n_v = len(verts)
    zf = verts[:, 2] / max(float(verts[:, 2].max()), 1e-4)
    centers = np.array([0.15, 0.40, 0.62, 0.78, 0.93], dtype=np.float64)
    j_idx = np.zeros((n_v, 4), dtype=np.uint16)
    j_w = np.zeros((n_v, 4), dtype=np.float32)
    for i in range(n_v):
        d = np.abs(zf[i] - centers)
        w_all = np.exp(-((d / 0.18) ** 2))
        top4 = np.argsort(w_all)[::-1][:4]
        ws = w_all[top4]
        ws /= ws.sum()
        j_idx[i] = top4.astype(np.uint16)
        j_w[i] = ws.astype(np.float32)
    return j_idx, j_w


def _make_uv_sphere(radius: float = 0.35, n_lat: int = 16, n_lon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    uvs = [[0.5, 1.0]]
    faces = []
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([radius * st * np.cos(phi), radius * st * np.sin(phi), radius * ct])
            uvs.append([j / n_lon, 1.0 - i / n_lat])
    b_idx = len(verts)
    verts.append([0.0, 0.0, -radius])
    uvs.append([0.5, 0.0])

    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    lr = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([lr + j, b_idx, lr + (j + 1) % n_lon])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(uvs, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 1. Wardrobe Engine Tests (Conform + Collision + Weight Transfer + Body Cull)
# ---------------------------------------------------------------------------


def test_wardrobe_starter_conform_weights_and_cull() -> None:
    rest_v, body_f, _ = _make_humanoid_mesh()
    def_v = _deform_body_wider_hips_taller_torso(rest_v)
    body_j, body_w = _make_body_skin_weights(def_v)

    # Generate starter garments: bodysuit + Vela Marr tailored suit + standalone pieces
    bodysuit = build_bodysuit_turnaround(rest_v, body_f)
    vela_suit = build_tailored_suit_blazer_trousers(rest_v, body_f, palette="vela_news_outfit_1")
    tshirt = build_tshirt(rest_v, body_f)
    trousers = build_trousers(rest_v, body_f)
    boots = build_boots(rest_v, body_f)

    assert len(vela_suit) == 3  # inner_shell (L1), trousers (L1), blazer (L2)
    assert vela_suit[-1].material_color == VELA_MARR_NEWS_OUTFIT_1_PALETTE["blazer"]
    for g in [bodysuit, *vela_suit, tshirt, trousers, boots]:
        assert g.verts.shape[0] > 16
        assert g.faces.shape[0] > 16
        assert g.uvs is not None
        assert float(g.uvs.min()) >= 0.0 and float(g.uvs.max()) <= 1.0

    # Fit 22-bone collision capsules on deformed body
    capsules = fit_collision_capsules_from_mesh(def_v)
    assert len(capsules) == 22

    # Conform multi-layer Vela suit onto wider-hip / taller-torso deformed body
    conformed = conform_wardrobe_stack(rest_v, body_f, def_v, vela_suit, capsules=capsules)
    assert len(conformed) == 3
    assert [cg.layer for cg in conformed] == sorted(cg.layer for cg in conformed)

    def_norms = compute_vertex_normals(def_v, body_f).astype(np.float32)
    for cg in conformed:
        # Zero body poke-through verified both internally and independently
        assert cg.max_penetration_m <= 1e-4, f"{cg.name} penetrated inner collider by {cg.max_penetration_m}"
        pen_body, _ = measure_surface_penetration(cg.verts, def_v, def_norms)
        assert pen_body <= 1e-4, f"{cg.name} poked through body by {pen_body}"

        # Transfer 4-bone skin weights & assert strict normalization
        gj, gw = transfer_garment_skin_weights(def_v, body_j, body_w, cg.verts, cg.faces, k_neighbors=6, laplacian_iters=2)
        assert gj.shape == (len(cg.verts), 4)
        assert gw.shape == (len(cg.verts), 4)
        w_sums = gw.sum(axis=1)
        assert np.all(np.abs(w_sums - 1.0) < 1e-4)
        assert np.all(gw >= 0.0)

    # Also test bodysuit conform + hidden body face culling with protected head/hands
    conformed_suit = conform_wardrobe_stack(rest_v, body_f, def_v, [bodysuit], capsules=capsules)
    prot_mask = build_protected_body_mask(def_v, head_z_frac=0.84)
    cull_res = cull_occluded_body_faces(def_v, body_f, conformed_suit, protected_vert_mask=prot_mask, max_dist_m=0.05)

    assert cull_res.savings_pct >= 15.0, f"Expected >= 15% culling savings, got {cull_res.savings_pct:.2f}%"
    assert cull_res.culled_count == cull_res.total_faces - len(cull_res.kept_faces)

    # 100% of head/protected faces MUST be preserved
    prot_faces = prot_mask[body_f[:, 0]] | prot_mask[body_f[:, 1]] | prot_mask[body_f[:, 2]]
    assert np.all(cull_res.keep_mask[prot_faces]), "Protected head/hand faces were erroneously culled!"


# ---------------------------------------------------------------------------
# 2. 22-Bone Physics Colliders, Soft Presets & Calibration/Checking Poses
# ---------------------------------------------------------------------------


def test_collision_capsules_presets_and_poses() -> None:
    verts, _, _ = _make_humanoid_mesh()
    # Provide partial explicit joints (rest fall back anatomically from mesh bbox)
    joint_heads = {
        "hip": [0.0, 0.0, 0.86],
        "chest": [0.0, 0.0, 1.24],
        "head": [0.0, 0.0, 1.52],
    }
    joint_tails = {
        "hip": [0.0, 0.0, 0.98],
        "chest": [0.0, 0.0, 1.39],
        "head": [0.0, 0.0, 1.70],
    }

    caps = fit_collision_capsules_from_mesh(verts, joint_heads, joint_tails)
    assert len(caps) == 22
    assert [c.bone_name for c in caps] == list(COLLISION_BONES_22)
    for c in caps:
        assert c.radius_m > 0.008
        assert c.length_m > 0.005
        rt = CapsuleCollider.from_dict(c.to_dict())
        assert rt.bone_name == c.bone_name
        assert abs(rt.radius_m - c.radius_m) < 1e-5

    # Soft presets & poses are valid and JSON-serializable
    assert set(PHYSICS_SOFT_PRESETS.keys()) >= {"general", "cloth_leather", "cloth_silk", "hair_ribbon"}
    assert set(CALIBRATION_POSES.keys()) >= {"a_pose", "open_a_ue", "t_pose", "stand_neutral", "bake_pose_mouth_open"}
    assert set(CHECKING_POSES.keys()) >= {"boxer", "run", "hands_fist", "squat", "reach_overhead"}
    json.dumps({"soft": PHYSICS_SOFT_PRESETS, "cal": CALIBRATION_POSES, "chk": CHECKING_POSES})


# ---------------------------------------------------------------------------
# 3. Role LOD Baker, `character.moppet.json`, USD Hair Groom & Engine Auto-Setup
# ---------------------------------------------------------------------------


def test_lod_baker_sidecar_groom_usda_and_engine_autosetup(tmp_path: Path) -> None:
    verts, faces, uvs = _make_uv_sphere(radius=0.35, n_lat=18, n_lon=24)
    n_v, n_f = len(verts), len(faces)
    assert n_f > 700

    # Strongly protect "eye/lip" region (top cap z > 0.27)
    protect = np.ones(n_v, dtype=np.float32)
    protected_idx = np.where(verts[:, 2] > 0.27)[0]
    protect[protected_idx] = 100.0
    assert len(protected_idx) >= 5

    # Test explicit role target budgets + protection survival
    lods = bake_role_lods(
        verts,
        faces,
        uvs=uvs,
        protect_weights=protect,
        roles=("hero", "multiplayer", "crowd"),
        target_overrides={"hero": 550, "multiplayer": 360, "crowd": 200},
    )
    assert set(lods.keys()) == {"hero", "multiplayer", "crowd"}
    assert lods["hero"].actual_faces <= 550
    assert lods["multiplayer"].actual_faces <= 360
    assert lods["crowd"].actual_faces <= 200
    assert lods["hero"].actual_faces > lods["multiplayer"].actual_faces > lods["crowd"].actual_faces
    for role, lm in lods.items():
        assert lm.within_budget
        assert lm.uvs is not None and lm.uvs.shape == (len(lm.verts), 2)
        assert int(lm.faces.max()) < len(lm.verts)
        # All protected eye/lip vertices survive decimation
        survived = set(lm.vert_map.tolist())
        assert all(int(pi) in survived for pi in protected_idx), f"Protected vertices lost in {role} LOD"

    # Relative LOD0-LOD3 chain sanity check
    chain = bake_lod_chain(verts, faces, uvs=uvs, ratios=(1.0, 0.6, 0.35, 0.2))
    assert len(chain) == 4
    assert ROLE_TRIANGLE_BUDGETS["cinematic"] == (150_000, 250_000)
    assert ROLE_TRIANGLE_BUDGETS["crowd"] == (5_000, 20_000)

    # Export USD BasisCurves hair groom
    strands = [
        np.array(
            [[0.02 * s, 0.0, 1.68 - 0.04 * k] for k in range(6)],
            dtype=np.float32,
        )
        for s in range(-3, 4)
    ]
    groom_path = export_hair_groom_usda(strands, tmp_path / "vela_hair.usda")
    usda_txt = groom_path.read_text(encoding="utf-8")
    assert usda_txt.startswith("#usda 1.0")
    assert 'def BasisCurves "Strands"' in usda_txt
    assert "curveVertexCounts = [6, 6, 6, 6, 6, 6, 6]" in usda_txt
    assert "primvars:groom_root_uv" in usda_txt

    # Write canonical sidecar JSON
    h_verts, _, _ = _make_humanoid_mesh(n_lat=20, n_lon=16)
    caps = fit_collision_capsules_from_mesh(h_verts)
    sc_path = write_moppet_sidecar(
        tmp_path / "character.moppet.json",
        "vela_marr",
        role="hero",
        lod_summary=lods,
        collision_capsules=caps,
        groom_usda_path=groom_path,
        light_room="softbox_beauty",
        lut_preset="filmic_agx",
    )
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    assert sc["character_name"] == "vela_marr"
    assert sc["physics"]["capsule_count"] == 22
    assert sc["hair_groom"]["usda_path"].endswith("vela_hair.usda")

    # Generate all 4 engine auto-setup scripts & verify Python syntax cleanly
    scripts = generate_all_autosetup_scripts(sc_path, tmp_path / "autosetup")
    assert set(scripts.keys()) == {"blender", "ue5", "ue5_metahuman", "unity"}
    py_compile.compile(str(scripts["blender"]), doraise=True)
    py_compile.compile(str(scripts["ue5"]), doraise=True)
    py_compile.compile(str(scripts["ue5_metahuman"]), doraise=True)

    cs_text = scripts["unity"].read_text(encoding="utf-8")
    assert "class MoppetAutoSetup : AssetPostprocessor" in cs_text
    assert "character.moppet.json" in cs_text
    assert "CapsuleCollider" in cs_text


# ---------------------------------------------------------------------------
# 4. Multi-Pass ControlNet Renderer (All 7 Passes + Blender Companion Syntax)
# ---------------------------------------------------------------------------


def test_multipass_controlnet_renderer_all_7_passes(tmp_path: Path) -> None:
    verts, faces, _ = _make_humanoid_mesh(n_lat=20, n_lon=18)
    # Assign 3 distinct material IDs along height (boots, trousers/torso, head)
    zf = verts[:, 2] / float(verts[:, 2].max())
    mat_ids = np.where(zf > 0.82, 2, np.where(zf > 0.45, 1, 0)).astype(np.int32)
    vert_cols = np.column_stack([0.4 + 0.4 * zf, 0.55 - 0.1 * zf, 0.72 - 0.2 * zf]).astype(np.float32)

    cams = default_turnaround_cameras(verts, res=(256, 256), views=("front",))
    # First render without external ref -> self-match IoU == 1.0
    res1 = render_multipass_cpu(
        verts,
        faces,
        cams,
        tmp_path / "passes_self",
        vert_colors=vert_cols,
        material_ids=mat_ids,
        passes=RENDER_PASS_KINDS,
        res=(256, 256),
    )
    front_info = res1["views"]["front"]
    assert front_info["foreground_pixels"] > 1000
    assert front_info["silhouette_iou"] == pytest.approx(1.0, abs=1e-5)

    p = front_info["passes"]
    for req in ("beauty", "normal", "depth16", "canny", "openpose", "openpose_json", "material_id", "silhouette_xor"):
        assert Path(p[req]).exists(), f"Missing rendered pass '{req}'"

    # Verify 16-bit depth PNG dtype & dynamic range
    depth_img = cv2.imread(p["depth16"], cv2.IMREAD_UNCHANGED)
    assert depth_img is not None
    assert depth_img.dtype == np.uint16
    assert depth_img.shape == (256, 256)
    assert int(depth_img.max()) > 50000 and int(depth_img.min()) == 0

    # Verify OpenPose JSON structure (COCO-18 -> 54 floats)
    op_data = json.loads(Path(p["openpose_json"]).read_text(encoding="utf-8"))
    kpts = op_data["people"][0]["pose_keypoints_2d"]
    assert len(kpts) == len(COCO18_JOINT_NAMES) * 3
    assert set(op_data["keypoints_named"].keys()) == set(COCO18_JOINT_NAMES)

    # Verify Canny has edges and Material ID has >= 3 distinct foreground colors
    canny_arr = np.array(Image.open(p["canny"]))
    assert int((canny_arr > 0).sum()) > 50
    mat_arr = np.array(Image.open(p["material_id"]))
    uniq_colors = np.unique(mat_arr.reshape(-1, 3), axis=0)
    assert len(uniq_colors) >= 4  # background + 3 materials

    # Verify silhouette_xor with shifted reference produces realistic partial IoU + red/blue/green pixels
    beauty_alpha = np.array(Image.open(p["beauty"]))[..., 3] > 20
    shifted_ref = np.roll(beauty_alpha, shift=12, axis=1)
    res2 = render_multipass_cpu(
        verts,
        faces,
        cams,
        tmp_path / "passes_xor",
        ref_silhouettes={"front": shifted_ref},
        passes=("silhouette_xor",),
        res=(256, 256),
    )
    iou2 = res2["views"]["front"]["silhouette_iou"]
    assert 0.2 < iou2 < 0.98
    xor_arr = np.array(Image.open(res2["views"]["front"]["passes"]["silhouette_xor"]))
    # Green match, Red ref-only, Blue mesh-only must all appear
    assert np.any((xor_arr[..., 1] > 180) & (xor_arr[..., 0] < 50))
    assert np.any((xor_arr[..., 0] > 180) & (xor_arr[..., 1] < 80))
    assert np.any((xor_arr[..., 2] > 180) & (xor_arr[..., 0] < 80))

    # Companion headless Blender script compiles cleanly
    blender_script = Path(__file__).resolve().parents[2] / "blender" / "render_passes.py"
    py_compile.compile(str(blender_script), doraise=True)


# ---------------------------------------------------------------------------
# 5. Full `moppet-mcp` v2 Tools, Snapshot Undo/Redo & Native PNG Return
# ---------------------------------------------------------------------------


def test_mcp_server_v2_tools_undo_redo_and_inline_png(tmp_path: Path) -> None:
    expected_tools = {
        "moppet_doctor",
        "moppet_ingest",
        "moppet_build",
        "moppet_refine",
        "moppet_score",
        "moppet_refine_morphs",
        "moppet_refine_bezier_pins",
        "moppet_sculpt_cycles",
        "moppet_set_skin_layer",
        "moppet_set_hair_style_and_dye",
        "moppet_fit_wardrobe",
        "moppet_set_expression",
        "moppet_render_pass",
        "moppet_export_lod",
        "moppet_undo",
        "moppet_redo",
    }
    registered_sync = set(mcp_server.list_registered_tool_names())
    assert expected_tools.issubset(registered_sync), f"Missing MCP tools: {expected_tools - registered_sync}"

    # Verify MCPServer protocol list_tools() matches
    listed_async = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert expected_tools.issubset(listed_async)

    # Initialize a clean test project
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    proj_dir = tmp_path / "vela_proj"
    proj = MoppetProject(proj_dir)
    proj.init_recipe(refs_dir, name="vela_marr")
    r0 = proj.load_recipe()
    assert r0.skin.layers == []
    assert r0.hair.dye_strength_a == 0.0
    assert r0.base.targets == {}

    # Step 1: SkinGen layer
    out_skin = json.loads(
        mcp_server.moppet_set_skin_layer(
            str(proj_dir),
            {"name": "vela_nails", "kind": "nails", "color_srgb": "#B8A0BC", "opacity": 0.9},
        )
    )
    assert out_skin["ok"] and out_skin["total_layers"] == 1
    r1 = proj.load_recipe()
    assert len(r1.skin.layers) == 1 and r1.skin.layers[0]["name"] == "vela_nails"

    # Step 2: Hair style & dye
    out_hair = json.loads(
        mcp_server.moppet_set_hair_style_and_dye(
            str(proj_dir),
            archetype="side_part_bob",
            root_color="#484038",
            tip_color="#EAE3D8",
            dye_color_a="#9B82C4",
            dye_strength_a=0.35,
            base_color_map_strength=0.85,
        )
    )
    assert out_hair["ok"]
    r2 = proj.load_recipe()
    assert r2.hair.archetype == "side_part_bob"
    assert r2.hair.dye_strength_a == pytest.approx(0.35)

    # Step 3: Morph weights
    out_morph = json.loads(
        mcp_server.moppet_refine_morphs(str(proj_dir), {"nose_bridge_height": 0.25, "jaw_width": -0.15})
    )
    assert out_morph["ok"] and out_morph["total_morphs"] == 2
    r3 = proj.load_recipe()
    assert r3.base.targets["nose_bridge_height"] == pytest.approx(0.25)

    # Step 4: Undo back through S2 -> S1 -> S0 and verify exact snapshot restoration
    u1 = json.loads(mcp_server.moppet_undo(str(proj_dir)))
    assert u1["ok"]
    assert proj.load_recipe().base.targets == {}
    assert proj.load_recipe().hair.archetype == "side_part_bob"

    u2 = json.loads(mcp_server.moppet_undo(str(proj_dir)))
    assert u2["ok"]
    assert proj.load_recipe().hair.dye_strength_a == pytest.approx(0.0)
    assert len(proj.load_recipe().skin.layers) == 1

    u3 = json.loads(mcp_server.moppet_undo(str(proj_dir)))
    assert u3["ok"]
    assert proj.load_recipe().skin.layers == []

    # Undo at bottom fails gracefully
    u_empty = json.loads(mcp_server.moppet_undo(str(proj_dir)))
    assert u_empty["ok"] is False and u_empty["reason"] == "nothing_to_undo"

    # Step 5: Redo forward S0 -> S1 -> S2 -> S3
    assert json.loads(mcp_server.moppet_redo(str(proj_dir)))["ok"]
    assert len(proj.load_recipe().skin.layers) == 1
    assert json.loads(mcp_server.moppet_redo(str(proj_dir)))["ok"]
    assert proj.load_recipe().hair.dye_strength_a == pytest.approx(0.35)
    assert json.loads(mcp_server.moppet_redo(str(proj_dir)))["ok"]
    assert proj.load_recipe().base.targets["nose_bridge_height"] == pytest.approx(0.25)
    assert json.loads(mcp_server.moppet_redo(str(proj_dir)))["ok"] is False

    # Step 6: Expression + Wardrobe + Bezier pins + Sculpt cycles + Export LOD + Render Pass (with inline PNG)
    expr_out = json.loads(
        mcp_server.moppet_set_expression(
            str(proj_dir),
            {"browInnerUp": 0.7, "mouthSmileLeft": 0.8, "eyeSquintLeft": 0.5},
            compute_wrinkles=True,
        )
    )
    assert expr_out["ok"]
    assert expr_out["wrinkle_region_weights"]["forehead_glabella"] > 0.2
    assert expr_out["wrinkle_region_weights"]["nasolabial_cheek"] > 0.2

    wardrobe_out = json.loads(
        mcp_server.moppet_fit_wardrobe(str(proj_dir), ["bodysuit_turnaround"], cull_hidden_body=True)
    )
    assert wardrobe_out["ok"]
    assert wardrobe_out["capsule_count"] == 22
    assert wardrobe_out["cull_summary"]["savings_pct"] >= 10.0

    pins_out = json.loads(
        mcp_server.moppet_refine_bezier_pins(
            str(proj_dir),
            [{"view_name": "front", "feature_id": "jaw_l", "control_pts_px": [[120, 240], [160, 290]]}],
        )
    )
    assert pins_out["ok"] and pins_out["pin_count"] == 1

    cycles_out = json.loads(mcp_server.moppet_sculpt_cycles(str(proj_dir)))
    assert cycles_out["ok"] and len(cycles_out["cycles"]) == 5

    lod_out = json.loads(mcp_server.moppet_export_lod(str(proj_dir), role="crowd", generate_autosetup=True))
    assert lod_out["ok"]
    assert Path(lod_out["sidecar_path"]).exists()
    assert Path(lod_out["autosetup_scripts"]["blender"]).exists()

    # Render pass returns native McpImage + manifest JSON (both directly and via MCP call_tool)
    rp_res = mcp_server.moppet_render_pass(
        str(proj_dir), view_name="front", passes=["beauty", "depth16", "canny"], inline_png=True
    )
    assert isinstance(rp_res, list) and len(rp_res) == 2
    assert isinstance(rp_res[0], mcp_server.McpImage)
    rp_manifest = json.loads(rp_res[1])
    assert Path(rp_manifest["views"]["front"]["passes"]["beauty"]).exists()

    call_res = asyncio.run(
        mcp_server.mcp.call_tool(
            "moppet_render_pass",
            {"project_dir": str(proj_dir), "view_name": "front", "passes": ["beauty"], "inline_png": True},
        )
    )
    blocks = call_res.content if hasattr(call_res, "content") else (call_res[0] if isinstance(call_res, tuple) else call_res)
    block_types = [getattr(b, "type", None) for b in blocks]
    assert "image" in block_types and "text" in block_types


# ---------------------------------------------------------------------------
# 6. Multi-Species 4-Tier Registry Tests
# ---------------------------------------------------------------------------


def test_species_registry_four_tiers_and_autorig_templates() -> None:
    reg = SpeciesRegistry()
    tiers = reg.list_tiers()
    assert tiers == [
        "humanoid_hd_v2",
        "stylized_humanoid",
        "quadruped_cc0",
        "custom_species_autorig",
    ]
    assert DEFAULT_SPECIES_REGISTRY.list_tiers() == tiers

    # Capability checks
    hd = reg.get("humanoid_hd_v2")
    assert hd.supports_arkit_52 and hd.supports_human_hair and hd.supports_wardrobe
    quad = reg.get("quadruped_cc0")
    assert not quad.supports_arkit_52 and not quad.supports_wardrobe and quad.expected_bone_count == 34

    # Smart species hint resolution
    assert reg.resolve_tier("photoreal woman").tier == "humanoid_hd_v2"
    assert reg.resolve_tier("anime character").tier == "stylized_humanoid"
    assert reg.resolve_tier("wolf").tier == "quadruped_cc0"
    assert reg.resolve_tier("robbi robot creature").tier == "custom_species_autorig"

    # Auto-rig skeleton seed generation for quadruped & custom creatures
    quad_verts = np.array(
        [
            [x, y, z]
            for x in (-0.25, 0.0, 0.25)
            for y in (-0.65, 0.0, 0.65)
            for z in (0.0, 0.45, 0.90)
        ],
        dtype=np.float32,
    )
    q_bones = reg.build_autorig_skeleton_template(quad_verts, "quadruped_cc0")
    q_names = {b["name"] for b in q_bones}
    assert {"root", "pelvis", "chest", "head", "tail_01", "front_paw_l", "hind_paw_r"}.issubset(q_names)
    for b in q_bones:
        assert b["parent"] is None or b["parent"] in q_names
        assert np.linalg.norm(np.array(b["tail"]) - np.array(b["head"])) > 1e-4

    custom_bones = reg.build_autorig_skeleton_template(quad_verts, "custom_species_autorig")
    c_names = {b["name"] for b in custom_bones}
    assert "root" in c_names and "head" in c_names
    assert len(custom_bones) >= 10
    for b in custom_bones:
        assert b["parent"] is None or b["parent"] in c_names


# ---------------------------------------------------------------------------
# 7. Rust-vs-NumPy Numerical Parity Tests for All 5 Phase 4 Kernels
# ---------------------------------------------------------------------------


def test_numpy_fallback_all_5_wardrobe_lod_kernels() -> None:
    """Exercise all 5 kernels explicitly via pure-NumPy path (`force_numpy=True`)."""
    body_v, body_f, _ = _make_uv_sphere(0.20, n_lat=10, n_lon=14)
    body_n = compute_vertex_normals(body_v, body_f).astype(np.float32)
    garment_v = (body_v * 1.04).astype(np.float32)
    garment_f = body_f.copy()
    garment_n = compute_vertex_normals(garment_v, garment_f).astype(np.float32)

    tri_idx, bary, offs = bind_garment_cage(body_v, body_f, garment_v)
    warped = bary_cage_conform(body_v * 1.1, body_f, tri_idx, bary, offs, force_numpy=True)
    assert warped.shape == garment_v.shape

    pushed = layer_collision_pushout(
        body_v * 0.98,
        body_n,
        body_f,
        c_verts=body_v,
        c_normals=body_n,
        min_clearance_m=0.005,
        smooth_iters=2,
        force_numpy=True,
    )
    assert np.all(np.linalg.norm(pushed, axis=1) >= 0.204)

    src_j, src_w = _make_body_skin_weights(body_v)
    oj, ow = transfer_skin_weights(body_v, src_j, src_w, garment_v, k_neighbors=4, force_numpy=True)
    assert oj.shape == (len(garment_v), 4)
    assert np.all(np.abs(ow.sum(axis=1) - 1.0) < 1e-4)

    keep = cull_hidden_body_faces(body_v, body_f, garment_v, garment_n, max_dist_m=0.04, margin_m=0.001, force_numpy=True)
    assert keep.dtype == bool and int((~keep).sum()) > len(body_f) // 2

    ov, of, vmap = decimate_mesh_qem(body_v, body_f, len(body_f) // 2, force_numpy=True)
    assert len(of) <= len(body_f) // 2
    assert len(vmap) == len(ov)


@pytest.mark.skipif(
    not has_wardrobe_lod_rust_ops(),
    reason="moppet_core native library not yet rebuilt with Phase 4 wardrobe_lod symbols",
)
def test_rust_vs_numpy_parity_all_5_wardrobe_lod_kernels() -> None:
    """Strictly assert numerical parity (atol <= 1e-4) between Rust and NumPy across all 5 Phase 4 kernels."""
    body_v, body_f, _ = _make_uv_sphere(0.22, n_lat=12, n_lon=16)
    def_v = (body_v * np.array([1.12, 1.05, 1.08], dtype=np.float32)).astype(np.float32)
    body_n = compute_vertex_normals(def_v, body_f).astype(np.float32)
    garment_v = (body_v * 1.05).astype(np.float32)
    garment_f = body_f.copy()
    garment_n = compute_vertex_normals(garment_v, garment_f).astype(np.float32)

    # 1. cb_bary_cage_conform_f32
    tri_idx, bary, offs = bind_garment_cage(body_v, body_f, garment_v)
    w_rs = bary_cage_conform(def_v, body_f, tri_idx, bary, offs, offset_scale=1.15, force_numpy=False)
    w_np = bary_cage_conform(def_v, body_f, tri_idx, bary, offs, offset_scale=1.15, force_numpy=True)
    np.testing.assert_allclose(w_rs, w_np, atol=1e-4)

    # 2. cb_layer_collision_pushout_f32
    cap_a = np.array([[0.0, 0.0, -0.10]], dtype=np.float32)
    cap_b = np.array([[0.0, 0.0, 0.10]], dtype=np.float32)
    cap_r = np.array([0.21], dtype=np.float32)
    p_rs = layer_collision_pushout(
        garment_v, garment_n, garment_f, def_v, body_n, cap_a, cap_b, cap_r, min_clearance_m=0.005, smooth_iters=2, force_numpy=False
    )
    p_np = layer_collision_pushout(
        garment_v, garment_n, garment_f, def_v, body_n, cap_a, cap_b, cap_r, min_clearance_m=0.005, smooth_iters=2, force_numpy=True
    )
    np.testing.assert_allclose(p_rs, p_np, atol=1e-4)

    # 3. cb_transfer_skin_weights_f32
    src_j, src_w = _make_body_skin_weights(def_v)
    j_rs, w_rs_sk = transfer_skin_weights(def_v, src_j, src_w, garment_v, k_neighbors=6, force_numpy=False)
    j_np, w_np_sk = transfer_skin_weights(def_v, src_j, src_w, garment_v, k_neighbors=6, force_numpy=True)
    np.testing.assert_array_equal(j_rs, j_np)
    np.testing.assert_allclose(w_rs_sk, w_np_sk, atol=1e-4)

    # 4. cb_cull_hidden_body_faces_f32
    c_rs = cull_hidden_body_faces(body_v, body_f, garment_v, garment_n, max_dist_m=0.04, margin_m=0.001, force_numpy=False)
    c_np = cull_hidden_body_faces(body_v, body_f, garment_v, garment_n, max_dist_m=0.04, margin_m=0.001, force_numpy=True)
    np.testing.assert_array_equal(c_rs, c_np)

    # 5. cb_decimate_mesh_qem_f32 (use deterministic non-symmetric surface so no rotational 1e-16 ties exist)
    rng = np.random.default_rng(12345)
    asym_v = (def_v + rng.uniform(-0.004, 0.004, size=def_v.shape)).astype(np.float32)
    pw = np.where(asym_v[:, 2] > 0.16, 50.0, 1.0).astype(np.float32)
    target = len(body_f) // 2
    dv_rs, df_rs, dm_rs = decimate_mesh_qem(asym_v, body_f, target, protect_weights=pw, force_numpy=False)
    dv_np, df_np, dm_np = decimate_mesh_qem(asym_v, body_f, target, protect_weights=pw, force_numpy=True)
    assert dv_rs.shape == dv_np.shape
    assert df_rs.shape == df_np.shape
    np.testing.assert_array_equal(dm_rs, dm_np)
    np.testing.assert_array_equal(df_rs, df_np)
    np.testing.assert_allclose(dv_rs, dv_np, atol=1e-4)
