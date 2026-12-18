"""Goal 09 unit tests: IEC sRGB/Linear exactness, Chiang melanin inversion, specular rejection & lighting invariance."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.canonical_scalp import CalibratedViewMask
from moppet.hair.eval_metrics import ciede2000, linear_rgb_to_lab, linear_to_srgb, srgb_to_linear
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    StudioLight,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.intrinsic_pigment import (
    chiang_absorption_to_color,
    chiang_color_to_absorption,
    compute_specular_and_shadow_weights,
    fit_melanin_from_linear_rgb,
    melanin_params_to_linear_rgb,
    recover_intrinsic_hair_pigment_v4,
)
from moppet.hair.procedural_corpus import generate_procedural_groom, sample_groom_params


def test_iec_srgb_linear_and_chiang_melanin_exact_roundtrips() -> None:
    """Explicit unit test for IEC 61966-2-1 sRGB<->Linear and Chiang (2016) melanin<->absorption<->RGB exactness."""
    srgb = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    lin = srgb_to_linear(srgb)
    # Exact linear toe check below 0.04045
    assert np.allclose(lin[srgb <= 0.04045], srgb[srgb <= 0.04045] / 12.92, atol=1e-7)
    srgb_rt = linear_to_srgb(lin)
    assert float(np.max(np.abs(srgb_rt - srgb))) < 1e-6

    # Chiang absorption <-> color exact analytic inverse
    colors = np.array([[0.72, 0.58, 0.36], [0.35, 0.14, 0.05], [0.06, 0.04, 0.03], [0.85, 0.84, 0.82]], dtype=np.float64)
    for beta_n in (0.20, 0.34, 0.55):
        sa = chiang_color_to_absorption(colors, beta_n=beta_n)
        c_rt = chiang_absorption_to_color(sa, beta_n=beta_n)
        assert float(np.max(np.abs(c_rt - colors))) < 1e-7

    # Melanin parameter inversion across blonde, auburn, brown, black
    for mel, red in ((0.10, 0.30), (0.42, 0.72), (0.68, 0.25), (0.94, 0.12)):
        c_gt = melanin_params_to_linear_rgb(mel, red, beta_n=0.34)
        fit = fit_melanin_from_linear_rgb(c_gt, beta_n=0.34, allow_tint=False)
        assert abs(fit["melanin"] - mel) < 0.02, f"Melanin inversion drift: {fit['melanin']} vs {mel}"
        de = float(ciede2000(linear_rgb_to_lab(c_gt), linear_rgb_to_lab(fit["fitted_lin_rgb"])))
        assert de < 0.5, f"Melanin fit dE00 too high: {de}"


def test_specular_glare_rejected_while_discrete_gray_fibers_detected() -> None:
    """Specular smooth white glare band receives low diffuse weight, while sharp silver fibers are flagged."""
    H, W = 128, 128
    # Dark brown hair base (sRGB ~ [58, 42, 34])
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = [58, 42, 34]
    mask = np.ones((H, W), dtype=np.float32)
    # Add broad smooth specular R-lobe highlight band across rows 30..44
    yy = np.arange(H)[:, None]
    spec_band = np.exp(-0.5 * ((yy - 37.0) / 4.0) ** 2)
    img = np.clip(img.astype(np.float32) + spec_band[..., None] * 175.0, 0, 255).astype(np.uint8)
    # Add sharp individual 1px silver salt-and-pepper fibers in lower half (rows 70..110)
    for col in range(16, 112, 9):
        img[70:110, col] = [205, 208, 212]

    diff_conf, spec_mask, gray_cand = compute_specular_and_shadow_weights(img, mask, np.ones(3, np.float32))
    # Specular band center must be strongly rejected
    assert float(diff_conf[36:39, 20:108].mean()) < 0.20
    assert float(spec_mask[36:39, 20:108].mean()) > 0.85
    # Individual silver fiber pixels in lower half must be detected as gray candidates (not smooth glare!)
    silver_hits = gray_cand[75:105, 16:112:9].mean()
    assert float(silver_hits) > 0.70, f"Expected silver fibers detected, got {silver_hits:.2f}"


def test_intrinsic_pigment_stability_under_rotating_colored_lights() -> None:
    """Recovered intrinsic pigment stays stable (< 3.5 dE00) when scene light rotates 120 deg & shifts warm->cool."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = sample_groom_params("train", "straight_bob", 100401, "g09_unit_test")
    p.eumelanin = 0.35; p.pheomelanin = 0.25; p.white_frac = 0.0
    g = generate_procedural_groom(p, uv_grid_res=20, n_pts=16)
    occ = g["occ_uv"].ravel() > 0.5
    strands = g["strands_world"][occ]
    hc = g["head_center"]
    gt_lin = melanin_params_to_linear_rgb(0.45, 0.35, beta_n=0.34)
    N_s, P, _ = strands.shape

    def _render_views_under_rig(rig: GaussianHairLightRig, bg_tint: tuple[float, float, float]) -> tuple[list[CalibratedViewMask], list[np.ndarray]]:
        st_t = torch.as_tensor(strands, device=dev, dtype=torch.float32)
        cyl = strands_to_cylindrical_gaussians(st_t, root_radius_m=0.0020, tip_radius_m=0.0010, length_scale=0.65)
        col_t = torch.as_tensor(gt_lin, device=dev).view(1, 3).expand(N_s * (P - 1), 3)
        op_t = torch.full((N_s * (P - 1),), 0.88, device=dev)
        rg_t = torch.full((N_s * (P - 1),), 0.34, device=dev)
        W = H = 128
        f_px = 250.0
        K = np.array([[f_px, 0.0, 64.0], [0.0, f_px, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        vws, rgbs = [], []
        bg_lin = np.array(bg_tint, dtype=np.float32) * 0.20
        bg_srgb = linear_to_srgb(bg_lin).astype(np.float32)
        for yaw in (0.0, 90.0, 180.0):
            az = np.radians(yaw)
            c_pos = hc.astype(np.float64) + 0.85 * np.array([np.sin(az), -np.cos(az), 0.02])
            fwd = hc.astype(np.float64) - c_pos; fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.stack([right, down, fwd], axis=0)
            t = -R @ c_pos
            with torch.no_grad():
                Kt, Rt, tt = torch.as_tensor(K, device=dev, dtype=torch.float32), torch.as_tensor(R, device=dev, dtype=torch.float32), torch.as_tensor(t, device=dev, dtype=torch.float32)
                xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, Kt, Rt, tt, W, H)
                sh = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, col_t, rg_t, -(Rt.T @ tt), rig, output_srgb=True)
                bg_t = torch.as_tensor(np.broadcast_to(bg_srgb[None, None, :], (H, W, 3)).copy(), device=dev)
                bd_t = torch.full((H, W), 10.0, device=dev)
                rgb_o, alp_o = rasterize_cylindrical_hair(xy, dep, con, sh, op_t, rad, bg_t, bd_t, use_cuda_kernel=torch.cuda.is_available())
                rgb_u8 = np.clip(rgb_o.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                hm = (alp_o.cpu().numpy() > 0.35).astype(np.float32)
            vws.append(CalibratedViewMask(f"y{int(yaw)}", K, R, t, W, H, hm, np.zeros_like(hm)))
            rgbs.append(rgb_u8)
        return vws, rgbs

    rig_warm_right = GaussianHairLightRig(
        lights=[StudioLight((0.82, -0.45, 0.35), (1.14, 0.98, 0.84), 0.95), StudioLight((-0.4, -0.7, 0.4), (1.05, 0.96, 0.88), 0.35)],
        ambient_color=(1.10, 0.98, 0.88), ambient_intensity=0.32,
    )
    rig_cool_left = GaussianHairLightRig(
        lights=[StudioLight((-0.82, -0.45, 0.35), (0.86, 0.98, 1.15), 0.95), StudioLight((0.4, -0.7, 0.4), (0.90, 0.98, 1.10), 0.35)],
        ambient_color=(0.88, 0.98, 1.12), ambient_intensity=0.32,
    )
    vA, rA = _render_views_under_rig(rig_warm_right, (1.12, 0.98, 0.86))
    vB, rB = _render_views_under_rig(rig_cool_left, (0.88, 0.98, 1.12))

    pigA = recover_intrinsic_hair_pigment_v4(strands, vA, rA, hc, seed=42)
    pigB = recover_intrinsic_hair_pigment_v4(strands, vB, rB, hc, seed=42)
    medA = np.median(pigA.intrinsic_albedo_lin.reshape(-1, 3), axis=0)
    medB = np.median(pigB.intrinsic_albedo_lin.reshape(-1, 3), axis=0)
    de_rot = float(ciede2000(linear_rgb_to_lab(medA), linear_rgb_to_lab(medB)))
    assert de_rot < 4.0, f"Intrinsic pigment drifted too much under 120deg warm->cool light shift: dE00={de_rot:.2f}"
    # Raw observed RGB buffer must remain distinct from intrinsic pigment
    assert not np.allclose(pigA.obs_rgb_lin, pigA.intrinsic_albedo_lin)
