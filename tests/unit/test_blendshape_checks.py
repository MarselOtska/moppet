"""Unit tests for eval/blendshape_checks.py using synthetic meshes (no Blender, no real asset)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import blendshape_checks as bc  # noqa: E402


# ---------------------------------------------------------------------------------------------- name mapping
def test_arkit_list_is_52_unique():
    assert len(bc.ARKIT_52) == 52 == len(set(bc.ARKIT_52))
    assert "eyeBlinkLeft" in bc.ARKIT_52 and "tongueOut" in bc.ARKIT_52


@pytest.mark.parametrize("name,expected", [
    ("eyeBlinkLeft", "eyeBlinkLeft"),
    ("EyeBlinkLeft", "eyeBlinkLeft"),
    ("mouth_smile_right", "mouthSmileRight"),
    ("Eye-blink-L", "eyeBlinkLeft"),
    ("eyeBlink.r", "eyeBlinkRight"),
    ("l-brow-down", "browDownLeft"),
    ("jaw-open", "jawOpen"),
    ("viseme_aa", None),
    ("eyeLook-L", None),            # direction unknown -> not guessed
    ("nonsense", None),
])
def test_map_morph_name(name, expected):
    assert bc.map_morph_name(name) == expected


def test_coverage_reports_missing_and_extra():
    names = [n for n in bc.ARKIT_52 if n not in ("tongueOut", "cheekPuff")] + ["viseme_aa"]
    c = bc.arkit_coverage(names)
    assert c["missing"] == ["cheekPuff", "tongueOut"] or set(c["missing"]) == {"cheekPuff", "tongueOut"}
    assert c["extra_morphs"] == ["viseme_aa"] and c["n_present"] == 50 and not c["all_52_present"]
    full = bc.arkit_coverage(bc.ARKIT_52)
    assert full["all_52_present"] and full["n_present"] == 52


# ---------------------------------------------------------------------------------------------- geometry kernels
def test_closest_point_regions():
    a = np.array([[0., 0, 0]]); b = np.array([[1., 0, 0]]); c = np.array([[0., 1, 0]])
    cases = {  # query -> expected closest point
        (0.25, 0.25, 1.0): (0.25, 0.25, 0.0),      # face interior
        (-1.0, -1.0, 0.5): (0.0, 0.0, 0.0),        # vertex a
        (2.0, -1.0, 0.0): (1.0, 0.0, 0.0),         # vertex b
        (0.5, -1.0, 0.0): (0.5, 0.0, 0.0),         # edge ab
        (1.0, 1.0, 0.0): (0.5, 0.5, 0.0),          # edge bc
    }
    for q, e in cases.items():
        got = bc.closest_point_on_triangles(np.array([q]), a, b, c)[0]
        assert np.allclose(got, e, atol=1e-9), (q, got, e)


def _sheet(n=6, h=4e-3, z=0.0, up=True, x0=0.0, y0=0.0):
    xs, ys = np.meshgrid(np.arange(n) * h + x0, np.arange(n) * h + y0)
    V = np.stack([xs.ravel(), ys.ravel(), np.full(n * n, z)], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]] if up else [[a, d, b], [a, c, d]]
    return V, np.array(F, np.int64)


def _merge(parts):
    Vs, Fs, off = [], [], 0
    for V, F in parts:
        Vs.append(V); Fs.append(F + off); off += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def test_signed_penetration_sign_and_value():
    V, F = _sheet(up=True)                       # normals +z
    P = np.array([[0.01, 0.01, 0.002], [0.01, 0.01, -0.0015]])
    sd, _ = bc.signed_penetration(P, V, F, vn=bc.vertex_normals(V, F))
    assert sd[0] == pytest.approx(0.002, abs=1e-9) and sd[1] == pytest.approx(-0.0015, abs=1e-9)
    sd, _ = bc.signed_penetration(P, V, F, contact_m=0.0018)
    assert np.isinf(sd[0]) and sd[1] == pytest.approx(-0.0015, abs=1e-9)


def test_self_intersections_detects_crossing_only():
    # two triangles crossing each other
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.8, 0.6, 0.0]], float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    pairs = bc.self_intersecting_pairs(V, F)
    assert pairs.tolist() == [[0, 1]]
    # lift the second triangle clear -> none
    V2 = V.copy(); V2[3:, 2] += 2.0
    assert len(bc.self_intersecting_pairs(V2, F)) == 0
    # triangles sharing a vertex / edge never count
    Vs, Fs = _sheet()
    assert len(bc.self_intersecting_pairs(Vs, Fs)) == 0


def test_flip_and_fold_detection():
    V, F = _sheet()
    V1 = V.copy()
    V1[:, 2] = 0.0
    assert not bc.flipped_vs_neutral(V, V1, F).any()
    Vf = V.copy(); Vf[:, 2] = -V[:, 2] * 0 ; Vf[:, 0] = V[:, 0].max() - V[:, 0]    # mirror x -> all normals flip
    assert bc.flipped_vs_neutral(V, Vf, F).all()
    nb = bc.edge_neighbours(F)
    assert not bc.fold_overs(V, V1, F, nb).any()
    # a rigid rotation of the whole sheet is not a fold
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    assert not bc.fold_overs(V, V @ R.T, F, nb).any()
    # fold one vertex through its neighbours
    Vk = V.copy(); k = 2 * 6 + 2; Vk[k, :2] = V[k + 1, :2] + 0.003; Vk[k, 2] = 0.0
    Vk[k] = V[k] + np.array([0.012, 0.012, 0.0])
    assert bc.fold_overs(V, Vk, F, nb).any()


# ---------------------------------------------------------------------------------------------- full morph run
def _synthetic_face(gap=2e-3):
    """Three sheet pairs (lips, left eye, right eye); upper sheet faces down, lower faces up, `gap` apart."""
    parts, groups = [], {}
    for g, x0 in (("lips", 0.0), ("eyeL", 0.1), ("eyeR", 0.2)):
        Vl, Fl = _sheet(z=0.0, up=True, x0=x0)
        Vu, Fu = _sheet(z=gap, up=False, x0=x0)
        parts += [(Vl, Fl), (Vu, Fu)]
        groups[g] = (len(parts) - 2, len(parts) - 1)
    V, F = _merge(parts)
    off = np.cumsum([0] + [len(p[0]) for p in parts])
    return V, F, groups, off


def _landmark_map(V, F, groups, off):
    """478 landmarks: each bound to a vertex of the right sheet via (face, one-hot bary)."""
    fi = np.zeros(478, int); bary = np.zeros((478, 3)); bary[:, 0] = 1
    vert_to_face = {}
    for f, tri in enumerate(F):
        for k, v in enumerate(tri):
            vert_to_face.setdefault(int(v), (f, k))

    def bind(idx, part, salt):
        base = off[part]
        for n, i in enumerate(idx):
            v = base + 8 + (n * 3 + salt) % 16        # interior-ish vertices of the 6x6 grid
            f, k = vert_to_face[int(v)]
            fi[i] = f; bary[i] = np.eye(3)[k]

    bind(bc.LIP_UPPER + bc.LIP_INNER_UPPER, groups["lips"][1], 0)
    bind(bc.LIP_LOWER + bc.LIP_INNER_LOWER, groups["lips"][0], 0)
    bind([i for p in bc.LIP_INNER_PAIRS for i in p[:1]], groups["lips"][1], 1)
    bind([i for p in bc.LIP_INNER_PAIRS for i in p[1:]], groups["lips"][0], 1)
    bind(bc.EYE_L_UPPER + [p[0] for p in bc.EYE_PAIRS["left"]], groups["eyeL"][1], 0)
    bind(bc.EYE_L_LOWER + [p[1] for p in bc.EYE_PAIRS["left"]], groups["eyeL"][0], 0)
    bind(bc.EYE_R_UPPER + [p[0] for p in bc.EYE_PAIRS["right"]], groups["eyeR"][1], 0)
    bind(bc.EYE_R_LOWER + [p[1] for p in bc.EYE_PAIRS["right"]], groups["eyeR"][0], 0)
    return {"face_idx": fi.tolist(), "bary": bary.tolist()}


def test_region_pipeline_flags_penetration_only_when_sheets_cross():
    V, F, groups, off = _synthetic_face(gap=2e-3)
    lm = _landmark_map(V, F, groups, off)
    regions = bc.build_regions(V, F, lm)
    assert len(regions["lips"]["q_up"]) > 0 and len(regions["lips"]["q_low"]) > 0
    up_mask = np.zeros(len(V), bool)
    up_mask[off[groups["lips"][1]]:off[groups["lips"][1] + 1]] = True
    names = ["small_close", "cross_through", "scramble_nan", "ok_eye_close"]
    deltas = np.zeros((4, len(V), 3))
    deltas[0, up_mask, 2] = -1.0e-3                    # gap 2 -> 1 mm: no penetration
    deltas[1, up_mask, 2] = -3.5e-3                    # upper sheet ends 1.5 mm below the lower sheet
    deltas[2, 0, 0] = np.nan
    eyeL_up = np.zeros(len(V), bool); eyeL_up[off[groups["eyeL"][1]]:off[groups["eyeL"][1] + 1]] = True
    deltas[3, eyeL_up, 2] = -1.0e-3
    npz = {"verts": V, "faces": F, "morph_names": np.array(names), "morph_deltas": deltas}
    res, base = bc.check_morphs(npz, regions, weights=(1.0, 0.5))
    assert base["lips"]["self_intersections"] == 0
    assert res["small_close"]["by_weight"]["1"]["regions"]["lips"]["penetrates"] is False
    r = res["cross_through"]["by_weight"]["1"]["regions"]["lips"]
    assert r["penetrates"] is True and r["penetration"]["min_signed_mm"] < -1.0
    # half weight leaves 0.25 mm gap above the lower sheet: clear
    assert res["cross_through"]["by_weight"]["0.5"]["regions"]["lips"]["penetrates"] is False
    assert res["cross_through"]["by_weight"]["1"]["max_disp_mm"] == pytest.approx(3.5, abs=1e-6)
    assert res["scramble_nan"]["delta_finite"] is False
    assert res["ok_eye_close"]["by_weight"]["1"]["regions"]["eyelid_left"]["penetrates"] is False
    cov = bc.arkit_coverage(names)
    summ = bc.summarize_morphs(res, cov, base)
    assert "scramble_nan" in summ["nonfinite"]
    assert any(t.startswith("cross_through@1:lips") for t in summ["penetration"])
    assert not any(t.startswith("small_close") for t in summ["penetration"])


def test_inverted_triangles_counted_in_region():
    V, F, groups, off = _synthetic_face()
    lm = _landmark_map(V, F, groups, off)
    regions = bc.build_regions(V, F, lm)
    lower = np.zeros(len(V), bool); lower[off[groups["lips"][0]]:off[groups["lips"][0] + 1]] = True
    d = np.zeros((1, len(V), 3))
    d[0, lower, 0] = -2.0 * (V[lower, 0] - V[lower, 0].mean())    # mirror the lower sheet in x: normals flip
    npz = {"verts": V, "faces": F, "morph_names": np.array(["mirror"]), "morph_deltas": d}
    res, _ = bc.check_morphs(npz, regions, weights=(1.0,))
    assert res["mirror"]["by_weight"]["1"]["regions"]["lips"]["inverted_tris_new"] > 0


def test_side_check_uses_plus_x_as_left():
    assert bc.side_check("eyeBlinkLeft", 0.03) is True
    assert bc.side_check("eyeBlinkLeft", -0.03) is False
    assert bc.side_check("mouthSmileRight", -0.02) is True
    assert bc.side_check("jawOpen", 0.0) is None


# ---------------------------------------------------------------------------------------------- ROM analysis
def test_analyse_rom_flags_new_intersections_and_folds(tmp_path):
    Vl, Fl = _sheet(z=0.0)
    # a second sheet 1 mm above; pose 1 pushes it through the first via a tilt, pose 0 is identity
    Vu, Fu = _sheet(z=1e-3, up=False, x0=1.3e-3, y0=0.9e-3)   # off-grid so crossings are generic
    V, F = _merge([(Vl, Fl), (Vu, Fu)])
    pose_ok = V.copy()
    pose_cross = V.copy()
    pose_cross[len(Vl):, 2] += np.linspace(0, -0.02, len(Vu)) * (np.arange(len(Vu)) % 6)   # tilt through the lower sheet
    np.savez(tmp_path / "rom.npz", rest=V, faces=F, pose_names=np.array(["ok", "cross"]),
             poses=np.stack([pose_ok, pose_cross]))
    out = bc.analyse_rom({"npz": str(tmp_path / "rom.npz")})
    assert out["poses"]["ok"]["self_intersections_new"] == 0
    assert out["poses"]["cross"]["self_intersections_new"] > 0
    assert "cross" in out["failing_poses"] and "ok" not in out["failing_poses"]
    assert out["all_poses_clean"] is False


def test_rom_pose_table_is_well_formed():
    poses = bc.rom_pose_table()
    names = [p["name"] for p in poses]
    assert len(names) == len(set(names))
    need = {"neck_yaw_-60", "neck_yaw_+60", "neck_pitch_-40", "neck_pitch_+40", "neck_roll_-30", "neck_roll_+30",
            "jaw_open_1.00", "jaw_open_0.50", "knee_l_flex_140", "elbow_r_flex_145"}
    assert need <= set(names)
    for p in poses:
        for r in p["rot"]:
            assert set(r["axis"]) & {"world", "hinge", "long"}
    # shoulder abduction is mirrored between sides
    a_l = next(p for p in poses if p["name"] == "shoulder_l_abduct_90")["rot"][0]["deg"]
    a_r = next(p for p in poses if p["name"] == "shoulder_r_abduct_90")["rot"][0]["deg"]
    assert a_l == -a_r


def test_missing_landmark_map_is_reported(tmp_path):
    V, F = _sheet()
    np.savez(tmp_path / "f.npz", verts=V, faces=F, morph_names=np.array(["eyeBlinkLeft"]),
             morph_deltas=np.zeros((1, len(V), 3)))
    r = bc.check_blendshapes(tmp_path / "f.npz", run_rom=False, landmark_map_path=tmp_path / "nope.json")
    assert r["verdict"]["pass"] is False and "landmark map not found" in r["verdict"]["reasons"][0]
    assert r["arkit"]["n_present"] == 1 and len(r["arkit"]["missing"]) == 51


# ---------------------------------------------------------------------------------------------- real asset (optional)
VELA = Path(__file__).resolve().parents[2] / "runs" / "vela_marr" / "02_face" / "face_fitted.npz"


@pytest.mark.skipif(not VELA.exists(), reason="Vela asset not present")
def test_vela_arkit_coverage_and_morph_run_without_rom():
    r = bc.check_blendshapes(VELA, run_rom=False, only_morphs={"eyeBlinkLeft", "jawOpen"})
    assert r["arkit"]["n_present"] == 52 and r["arkit"]["missing"] == []
    assert set(r["morphs"]) == {"eyeBlinkLeft", "jawOpen"}
    assert r["morphs"]["eyeBlinkLeft"]["by_weight"]["1"]["finite"]
