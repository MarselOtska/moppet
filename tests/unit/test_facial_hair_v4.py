"""Goal 11 Unit Tests — 5-Domain Physical Facial Hair, Void Guards, Face-Animation Binding & Bare-Skin Audit."""
from __future__ import annotations

import numpy as np

from moppet.hair.facial_hair import (
    DOMAIN_CHEEK_BEARD,
    DOMAIN_CHIN_JAW,
    DOMAIN_MUSTACHE,
    DOMAIN_NECK_STUBBLE,
    DOMAIN_SIDEBURN,
    audit_brow_eyelash_integration,
    deform_beard_strands_with_mesh,
    evaluate_void_crossings,
    generate_3d_beard_strands_from_refs,
)


def _make_synthetic_head_and_landmarks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Build a watertight spherical/ellipsoidal synthetic head mesh + 468 MediaPipe landmarks + 2 views."""
    n_lat, n_lon = 44, 64
    lats = np.linspace(-0.46 * np.pi, 0.46 * np.pi, n_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = []
    for ph in lats:
        for th in lons:
            # Ellipsoidal head centered at (0, 0, 1.60), face facing -Y
            x = 0.082 * np.cos(ph) * np.sin(th)
            y = -0.095 * np.cos(ph) * np.cos(th)
            z = 1.60 + 0.115 * np.sin(ph)
            verts.append([x, y, z])
    verts_np = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            # Outward normals: cross(d/d_theta, d/d_phi) = (0, -1, 0) at front face (th=0, y=-0.095)
            faces.append([a, b, c])
            faces.append([b, d, c])
    faces_np = np.asarray(faces, dtype=np.int32)
    hw = np.ones(len(verts_np), dtype=np.float32)

    # Populate 468 MediaPipe landmark array on the anterior face (-Y)
    lm = np.zeros((468, 3), dtype=np.float64)
    lm[:] = [0.0, -0.095, 1.60]
    lm[1] = [0.0, -0.105, 1.590]     # nose_tip
    lm[2] = [0.0, -0.098, 1.576]     # subnasale
    lm[98] = [-0.011, -0.096, 1.580] # nostril R
    lm[327] = [0.011, -0.096, 1.580] # nostril L
    lm[48] = [-0.015, -0.094, 1.581]
    lm[278] = [0.015, -0.094, 1.581]
    lm[0] = [0.0, -0.095, 1.563]     # upper lip top
    lm[17] = [0.0, -0.093, 1.547]    # lower lip bottom
    lm[61] = [-0.024, -0.090, 1.555] # mouth corner R
    lm[291] = [0.024, -0.090, 1.555] # mouth corner L
    # Populate upper & lower outer lip ring cleanly
    up_ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    lo_ids = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
    for idx_i, lid in enumerate(up_ids):
        t = (idx_i / (len(up_ids) - 1)) * 2.0 - 1.0
        lm[lid] = [0.024 * t, -0.094, 1.555 + 0.008 * (1.0 - t * t)]
    for idx_i, lid in enumerate(lo_ids):
        t = (idx_i / (len(lo_ids) - 1)) * 2.0 - 1.0
        lm[lid] = [0.024 * t, -0.093, 1.555 - 0.008 * (1.0 - t * t)]
    lm[152] = [0.0, -0.085, 1.505]    # chin_tip
    lm[172] = [-0.062, -0.045, 1.535] # jaw R
    lm[397] = [0.062, -0.045, 1.535]  # jaw L
    lm[33] = [-0.032, -0.088, 1.622]  # eye R
    lm[263] = [0.032, -0.088, 1.622]  # eye L
    lm[105] = [-0.030, -0.090, 1.640] # brow R
    lm[334] = [0.030, -0.090, 1.640]  # brow L
    lm[234] = [-0.078, -0.008, 1.600] # tragus R
    lm[454] = [0.078, -0.008, 1.600]  # tragus L

    # Synthesize 2 calibrated front/3-quarter views showing dark salt-and-pepper beard contrast on lower face
    H = W = 128
    K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    views = []
    for az_deg in (0.0, 35.0):
        az = np.radians(az_deg)
        cpos = np.array([0.55 * np.sin(az), -0.55 * np.cos(az), 1.58], dtype=np.float64)
        fwd = np.array([0.0, 0.0, 1.58]) - cpos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ cpos

        bare = np.full((H, W, 3), [195, 145, 118], dtype=np.uint8)
        ref = bare.copy()
        # Darker textured salt-and-pepper beard across lower half of image
        rng = np.random.default_rng(100 + int(az_deg))
        ref[52:112, 24:104] = [62, 48, 38]
        silv = rng.random((60, 80)) < 0.22
        ref[52:112, 24:104][silv] = [175, 173, 170]
        bd = np.full((H, W), 0.56, dtype=np.float32)
        views.append({"K": K, "R": R, "t": t, "ref_bearded_rgb": ref, "bare_clean_rgb": bare, "bare_depth": bd})

    return verts_np, faces_np, hw, lm, views


def test_v4_facial_hair_domains_void_guards_and_physical_pigment() -> None:
    """Verify all 5 domains, zero mouth/nostril crossings, zero head penetration & finite physical melanin."""
    verts, faces, hw, lm, views = _make_synthetic_head_and_landmarks()
    out = generate_3d_beard_strands_from_refs(
        verts, faces, hw, lm, views, n_strands=4000, n_pts=8, beard_mode="v4_physical_domains", seed=2026
    )
    st = out["strands"]
    assert st.shape == (4000, 8, 3)
    assert np.all(np.isfinite(st))

    doms = set(int(x) for x in np.unique(out["domain_id"]))
    assert {DOMAIN_CHIN_JAW, DOMAIN_MUSTACHE, DOMAIN_CHEEK_BEARD, DOMAIN_NECK_STUBBLE, DOMAIN_SIDEBURN}.issubset(doms)

    # Zero mouth/lip vermilion or nostril void crossings!
    vc = evaluate_void_crossings(st, lm)
    assert vc["mouth_crossing_strands"] == 0, f"Mouth void violated: {vc}"
    assert vc["nostril_crossing_strands"] == 0, f"Nostril void violated: {vc}"
    assert out["stats"]["head_penetration_pct"] == 0.0

    # Physical pigment bounds & discrete individual silver whiskers
    assert np.all(np.isfinite(out["hair_sigma_a_rgb"])) and np.all(out["hair_sigma_a_rgb"] >= 0.0)
    assert np.all((out["hair_melanin"] >= 0.0) & (out["hair_melanin"] <= 1.0))
    assert int(out["is_silver_fiber"].sum()) > 100
    assert float(out["hair_melanin"][out["is_silver_fiber"] > 0].max()) < 0.05

    # Brow & eyelash zone strictly uncontaminated
    brow_aud = audit_brow_eyelash_integration(st, lm)
    assert brow_aud["facial_roots_in_brow_lash_zone"] == 0


def test_face_animation_root_binding_zero_drift() -> None:
    """Deforming the jaw/cheek mesh by -22 deg jaw open + translation maintains 0.0000 mm root drift & exact length."""
    verts, faces, hw, lm, views = _make_synthetic_head_and_landmarks()
    out = generate_3d_beard_strands_from_refs(
        verts, faces, hw, lm, views, n_strands=2000, n_pts=8, beard_mode="v4_physical_domains", seed=77
    )
    # Apply nonlinear jaw-open rotation (-22 deg around TMJ pivot) + smile stretch
    v_def = verts.astype(np.float64).copy()
    pivot = np.array([0.0, -0.015, 1.565], dtype=np.float64)
    jaw_w = np.clip((1.565 - v_def[:, 2]) / 0.055, 0.0, 1.0)
    ang = -np.radians(22.0) * jaw_w
    ca, sa = np.cos(ang), np.sin(ang)
    dy = v_def[:, 1] - pivot[1]
    dz = v_def[:, 2] - pivot[2]
    v_def[:, 1] = pivot[1] + ca * dy - sa * dz
    v_def[:, 2] = pivot[2] + sa * dy + ca * dz
    v_def[:, 0] *= 1.0 + 0.04 * jaw_w

    st_anim = deform_beard_strands_with_mesh(
        out["root_face_idx"], out["root_bary"], out["local_darboux_offsets"], v_def, faces
    )
    # Exact root positions on deformed triangles
    f_sel = faces[out["root_face_idx"]]
    b = out["root_bary"]
    roots_expected = b[:, 0:1] * v_def[f_sel[:, 0]] + b[:, 1:2] * v_def[f_sel[:, 1]] + b[:, 2:3] * v_def[f_sel[:, 2]]
    root_drift_mm = float(np.linalg.norm(st_anim[:, 0, :] - roots_expected, axis=1).max() * 1000.0)
    assert root_drift_mm < 1e-3, f"Root drift too high: {root_drift_mm} mm"

    # Segment lengths strictly preserved (Darboux frame is orthonormal!)
    l_rest = np.linalg.norm(np.diff(out["strands"], axis=1), axis=-1).sum(axis=1)
    l_anim = np.linalg.norm(np.diff(st_anim, axis=1), axis=-1).sum(axis=1)
    assert float(np.max(np.abs(l_anim - l_rest)) * 1000.0) < 0.05


def test_v3_legacy_beard_mode_backward_compatible() -> None:
    """Retained v3_legacy mode stays callable for A/B ablations."""
    verts, faces, hw, lm, views = _make_synthetic_head_and_landmarks()
    out = generate_3d_beard_strands_from_refs(
        verts, faces, hw, lm, views, n_strands=1000, n_pts=6, beard_mode="v3_legacy", seed=2026
    )
    assert out["strands"].shape == (1000, 6, 3)
    assert out["stats"]["mode"] == "v3_legacy"
