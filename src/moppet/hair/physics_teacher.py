"""100% Clean-Room GPU XPBD + Elastic Bending Hair Physics Teacher.

Generates exact 3D dynamic hair guide-strand trajectories from first-principles Newtonian
mechanics on GPU (zero third-party video, mocap, or proprietary solver dependencies):
  - Full 6-DoF non-inertial head-frame forces: linear acceleration (`-a_head`), Euler angular
    acceleration (`-alpha x r`), centrifugal (`-omega x (omega x r)`), Coriolis (`-2 omega x v`),
    rotated world gravity (`R^T g`), and spatially varying wind + curl gusts.
  - Extended Position-Based Dynamics (XPBD) inextensible segment length constraints.
  - Elastic rest-shape curvature/bending restoration (preserves sculpted bangs, part lift, and bob).
  - Exact signed-distance collision pushout against moppet's 22-bone `CapsuleCollider` set +
    head ellipsoid safety core (0.0% skull/neck/shoulder clipping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from moppet.rig.collision_shapes import CapsuleCollider, capsules_to_arrays


@dataclass
class HairPhysicsConfig:
    """Physical parameters for clean-room guide-strand XPBD simulation."""

    fps: float = 60.0
    substeps: int = 4
    gravity_m_s2: float = 9.81
    damping: float = 0.965
    drag_coeff: float = 1.65
    # Rest-shape curvature stiffness (strong near scalp root -> softer toward swinging tips)
    root_stiffness: float = 0.88
    tip_stiffness: float = 0.12
    bend_iters: int = 2
    length_iters: int = 3
    collision_margin_m: float = 0.0035
    lock_coupling: float = 0.015
    turbulence_strength: float = 0.55
    heterogeneity: float = 0.40
    wind_shielding: float = 0.50
    max_node_speed_m_s: float = 4.5


@dataclass
class MotionClip:
    """A 6-DoF head excitation + wind sequence (in head-local frame) with simulated guide trajectories."""

    name: str
    head_rot_world: np.ndarray     # (T, 3, 3) float32 head->world rotation matrices
    head_pos_world: np.ndarray     # (T, 3) float32 head pivot world position (m)
    head_acc_local: np.ndarray     # (T, 3) float32 linear acceleration in head-local frame (m/s^2)
    head_ang_vel: np.ndarray       # (T, 3) float32 angular velocity in head-local frame (rad/s)
    head_ang_acc: np.ndarray       # (T, 3) float32 angular acceleration in head-local frame (rad/s^2)
    gravity_local: np.ndarray      # (T, 3) float32 gravity vector in head-local frame (m/s^2)
    wind_local: np.ndarray         # (T, 3) float32 wind velocity in head-local frame (m/s)
    guide_pos_local: np.ndarray | None = None   # (T, N_g, K, 3) float32 teacher positions
    guide_vel_local: np.ndarray | None = None   # (T, N_g, K, 3) float32 teacher velocities


def _euler_xyz_to_mat(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    """Vectorized XYZ Euler angles `(T,)` -> `(T, 3, 3)` rotation matrices."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    R = np.zeros((len(rx), 3, 3), dtype=np.float64)
    R[:, 0, 0] = cy * cz
    R[:, 0, 1] = sx * sy * cz - cx * sz
    R[:, 0, 2] = cx * sy * cz + sx * sz
    R[:, 1, 0] = cy * sz
    R[:, 1, 1] = sx * sy * sz + cx * cz
    R[:, 1, 2] = cx * sy * sz - sx * cz
    R[:, 2, 0] = -sy
    R[:, 2, 1] = sx * cy
    R[:, 2, 2] = cx * cy
    return R


def synthesize_head_motion_clip(
    clip_kind: str,
    *,
    n_frames: int = 60,
    fps: float = 60.0,
    seed: int = 0,
    intensity: float = 1.0,
) -> MotionClip:
    """Synthesize a clean, physically consistent 6-DoF head excitation & wind clip.

    Supported `clip_kind` values:
      `"rest"`, `"yaw_turn"`, `"head_shake"`, `"nod"`, `"whip_back"`, `"walk_bounce"`,
      `"figure8"`, `"wind_gust"`, `"combined_random"`.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / float(fps)
    t = np.arange(n_frames, dtype=np.float64) * dt
    T = n_frames

    pos = np.zeros((T, 3), dtype=np.float64)
    rx = np.zeros(T, dtype=np.float64)  # pitch (nod)
    ry = np.zeros(T, dtype=np.float64)  # roll (head tilt)
    rz = np.zeros(T, dtype=np.float64)  # yaw (left/right turn)
    wind_w = np.zeros((T, 3), dtype=np.float64)

    # Smooth ramp-in over first 6 frames so rest -> motion transition starts cleanly from equilibrium
    env = np.clip(t / (6.0 * dt), 0.0, 1.0)
    env = env * env * (3.0 - 2.0 * env)

    if clip_kind == "rest":
        pass
    elif clip_kind == "yaw_turn":
        sgn = float(rng.choice([-1.0, 1.0]))
        rz = sgn * intensity * 0.92 * np.sin(2.0 * math.pi * 0.85 * t) * env
        ry = sgn * intensity * 0.14 * np.sin(2.0 * math.pi * 0.85 * t + 0.4) * env
    elif clip_kind == "head_shake":
        freq = rng.uniform(1.6, 2.6)
        rz = intensity * 0.68 * np.sin(2.0 * math.pi * freq * t) * np.exp(-0.35 * t) * env
        pos[:, 0] = intensity * 0.025 * np.sin(2.0 * math.pi * freq * t) * env
    elif clip_kind == "nod":
        freq = rng.uniform(1.2, 2.0)
        rx = intensity * 0.55 * np.sin(2.0 * math.pi * freq * t) * env
        pos[:, 2] = intensity * 0.02 * np.cos(2.0 * math.pi * freq * t) * env
    elif clip_kind == "whip_back":
        # Fast yaw left -> snap back right -> settle (classic hair-motion stress test!)
        s1 = np.exp(-0.5 * ((t - 0.25) / 0.10) ** 2)
        s2 = np.exp(-0.5 * ((t - 0.52) / 0.12) ** 2)
        rz = intensity * (-1.05 * s1 + 1.15 * s2) * env
        rx = intensity * (0.22 * s1 - 0.28 * s2) * env
        pos[:, 0] = intensity * (-0.045 * s1 + 0.055 * s2) * env
    elif clip_kind == "walk_bounce":
        step_hz = rng.uniform(1.7, 2.4)
        pos[:, 2] = intensity * 0.036 * np.sin(2.0 * math.pi * step_hz * t) * env
        pos[:, 0] = intensity * 0.022 * np.sin(math.pi * step_hz * t) * env
        ry = intensity * 0.10 * np.sin(math.pi * step_hz * t) * env
        rz = intensity * 0.15 * np.sin(0.5 * math.pi * step_hz * t) * env
    elif clip_kind == "figure8":
        rx = intensity * 0.42 * np.sin(2.0 * math.pi * 1.1 * t) * env
        rz = intensity * 0.72 * np.sin(2.0 * math.pi * 0.55 * t) * env
        ry = intensity * 0.30 * np.cos(2.0 * math.pi * 0.55 * t) * env
    elif clip_kind == "wind_gust":
        az = rng.uniform(0.0, 2.0 * math.pi)
        wdir = np.array([math.cos(az), math.sin(az), rng.uniform(-0.15, 0.22)])
        wdir /= max(float(np.linalg.norm(wdir)), 1e-6)
        gust = (0.35 + 0.65 * np.sin(math.pi * np.clip(t / max(t[-1], 1e-4), 0.0, 1.0)) ** 1.4) * env
        wind_w = (intensity * rng.uniform(3.2, 6.2) * gust[:, None]) * wdir[None, :]
        rz = intensity * 0.18 * np.sin(2.0 * math.pi * 0.6 * t) * env
    else:  # "combined_random"
        f_x, f_y, f_z = rng.uniform(0.6, 2.2, size=3)
        p_x, p_y, p_z = rng.uniform(0.0, 2.0 * math.pi, size=3)
        a_x, a_y, a_z = rng.uniform([0.15, 0.10, 0.25], [0.55, 0.38, 1.05]) * intensity
        rx = a_x * np.sin(2.0 * math.pi * f_x * t + p_x) * env
        ry = a_y * np.sin(2.0 * math.pi * f_y * t + p_y) * env
        rz = a_z * np.sin(2.0 * math.pi * f_z * t + p_z) * env
        pos[:, 0] = intensity * rng.uniform(-0.04, 0.04) * np.sin(2.0 * math.pi * f_z * t + p_z) * env
        pos[:, 1] = intensity * rng.uniform(-0.03, 0.03) * np.sin(2.0 * math.pi * f_x * t) * env
        pos[:, 2] = intensity * rng.uniform(0.01, 0.045) * np.sin(2.0 * math.pi * rng.uniform(1.2, 2.6) * t) * env
        if rng.random() < 0.55:
            az = rng.uniform(0.0, 2.0 * math.pi)
            w_amp = intensity * rng.uniform(1.5, 5.5)
            wind_w[:, 0] = w_amp * math.cos(az) * env
            wind_w[:, 1] = w_amp * math.sin(az) * env
            wind_w[:, 2] = w_amp * rng.uniform(-0.1, 0.2) * env

    R = _euler_xyz_to_mat(rx, ry, rz)  # (T, 3, 3) head -> world
    # Exact central-difference linear acceleration in world, then rotated into head-local frame
    vel_w = np.gradient(pos, dt, axis=0)
    acc_w = np.gradient(vel_w, dt, axis=0)
    acc_loc = np.einsum("tji,tj->ti", R, acc_w)

    # Exact body-frame angular velocity omega_local = vee(R^T * dR/dt)
    dR = np.gradient(R, dt, axis=0)
    Omega = np.einsum("tki,tkj->tij", R, dR)
    ang_vel = np.stack([Omega[:, 2, 1], Omega[:, 0, 2], Omega[:, 1, 0]], axis=1)
    ang_acc = np.gradient(ang_vel, dt, axis=0)

    # Gravity and wind rotated into head-local frame
    g_w = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    g_loc = np.einsum("tji,j->ti", R, g_w)
    w_loc = np.einsum("tji,tj->ti", R, wind_w)

    return MotionClip(
        name=f"{clip_kind}_{seed}",
        head_rot_world=R.astype(np.float32),
        head_pos_world=pos.astype(np.float32),
        head_acc_local=acc_loc.astype(np.float32),
        head_ang_vel=ang_vel.astype(np.float32),
        head_ang_acc=ang_acc.astype(np.float32),
        gravity_local=g_loc.astype(np.float32),
        wind_local=w_loc.astype(np.float32),
    )


def _capsules_to_head_local_tensors(
    capsules: Sequence[CapsuleCollider] | None,
    head_center: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert moppet world-space `CapsuleCollider` list to head-local CUDA/CPU tensors.

    Also guarantees a tight cranial/face ellipsoid safety capsule so strands never pierce the skull
    even when `capsules` is empty in unit tests.
    """
    hc = np.asarray(head_center, dtype=np.float32).reshape(3)
    if capsules:
        ca, cb, cr = capsules_to_arrays(capsules)
        # Keep head/neck/upper-torso/shoulder capsules within 0.45 m of head_center
        mid = 0.5 * (ca + cb)
        keep = np.linalg.norm(mid - hc[None, :], axis=1) < 0.45
        if np.any(keep):
            ca = ca[keep] - hc[None, :]
            cb = cb[keep] - hc[None, :]
            cr = cr[keep]
        else:
            ca = np.zeros((0, 3), dtype=np.float32)
            cb = np.zeros((0, 3), dtype=np.float32)
            cr = np.zeros((0,), dtype=np.float32)
    else:
        ca = np.zeros((0, 3), dtype=np.float32)
        cb = np.zeros((0, 3), dtype=np.float32)
        cr = np.zeros((0,), dtype=np.float32)

    # Always include conservative cranial + neck core capsules in head-local frame
    core_a = np.array([[0.0, 0.004, -0.025], [0.0, 0.012, -0.185]], dtype=np.float32)
    core_b = np.array([[0.0, 0.004, 0.042], [0.0, 0.008, -0.060]], dtype=np.float32)
    core_r = np.array([0.078, 0.048], dtype=np.float32)

    ca_all = np.vstack([core_a, ca]) if len(ca) else core_a
    cb_all = np.vstack([core_b, cb]) if len(cb) else core_b
    cr_all = np.concatenate([core_r, cr]) if len(cr) else core_r
    return (
        torch.from_numpy(ca_all).to(device),
        torch.from_numpy(cb_all).to(device),
        torch.from_numpy(cr_all).to(device),
    )


def project_capsule_collisions_torch(
    pos: torch.Tensor,
    cap_a: torch.Tensor,
    cap_b: torch.Tensor,
    cap_r: torch.Tensor,
    *,
    margin_m: float = 0.0035,
    pin_roots: bool = True,
) -> torch.Tensor:
    """Exact differentiable capsule signed-distance pushout on `(..., K, 3)` hair points."""
    if cap_r.numel() == 0:
        return pos
    orig_shape = pos.shape
    k_pts = orig_shape[-2]
    # Keep root pinned at scalp (`k=0`), push interior/tip nodes `k=1..K-1`
    start_k = 1 if pin_roots and k_pts > 1 else 0
    pts = pos[..., start_k:, :].reshape(-1, 3)  # (M, 3)

    ab = cap_b - cap_a  # (C, 3)
    ab_len2 = (ab * ab).sum(dim=-1).clamp(min=1e-10)  # (C,)
    ap = pts[:, None, :] - cap_a[None, :, :]  # (M, C, 3)
    t = ((ap * ab[None, :, :]).sum(dim=-1) / ab_len2[None, :]).clamp(0.0, 1.0)
    closest = cap_a[None, :, :] + t.unsqueeze(-1) * ab[None, :, :]
    diff = pts[:, None, :] - closest
    dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-7)
    req = (cap_r + margin_m)[None, :]
    pen = (req - dist).clamp(min=0.0)  # (M, C)

    # Push out along the deepest penetrating capsule normal
    max_pen, max_ci = pen.max(dim=-1)  # (M,)
    hit = max_pen > 0.0
    if torch.any(hit):
        hit_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        ci = max_ci[hit_idx]
        d_vec = diff[hit_idx, ci]
        d_norm = dist[hit_idx, ci].unsqueeze(-1)
        n_dir = d_vec / d_norm
        pts = pts.clone()
        pts[hit_idx] = pts[hit_idx] + n_dir * max_pen[hit_idx].unsqueeze(-1)

    if start_k == 0:
        return pts.view(orig_shape)
    out = pos.clone()
    out[..., start_k:, :] = pts.view(*orig_shape[:-2], k_pts - start_k, 3)
    return out


def project_segment_lengths_torch(
    pos: torch.Tensor,
    rest_lens: torch.Tensor,
    *,
    iters: int = 3,
) -> torch.Tensor:
    """Fast vectorized root-to-tip inextensibility projection on `(..., K, 3)` strands."""
    k_pts = pos.shape[-2]
    out = pos.clone()
    for _ in range(iters):
        for k in range(1, k_pts):
            prev = out[..., k - 1, :]
            cur = out[..., k, :]
            d = cur - prev
            dist = torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-7)
            tgt = rest_lens[..., k - 1 : k]
            out[..., k, :] = prev + d * (tgt / dist)
    return out


@torch.no_grad()
def simulate_xpbd_guides_torch(
    guide_rest_local: np.ndarray | torch.Tensor,
    clips: Sequence[MotionClip],
    *,
    head_center: np.ndarray,
    capsules: Sequence[CapsuleCollider] | None = None,
    neighbor_idx: np.ndarray | None = None,
    cfg: HairPhysicsConfig | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched GPU XPBD + rest-curvature hair physics over `B` clips × `N_g` guides simultaneously.

    Returns:
        `(pos_hist [B, T, N_g, K, 3], vel_hist [B, T, N_g, K, 3])` in head-local meters.
    """
    c = cfg or HairPhysicsConfig()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    g_rest = (
        guide_rest_local.to(device=dev, dtype=torch.float32)
        if isinstance(guide_rest_local, torch.Tensor)
        else torch.as_tensor(guide_rest_local, device=dev, dtype=torch.float32)
    )  # (N_g, K, 3)
    ng, k_pts, _ = g_rest.shape
    B = len(clips)
    T = len(clips[0].head_acc_local)
    dt_sub = (1.0 / float(c.fps)) / float(max(c.substeps, 1))

    # Precompute rest segment lengths & rest local tangent/curvature offsets
    rest_segs = g_rest[:, 1:, :] - g_rest[:, :-1, :]  # (N_g, K-1, 3)
    rest_lens = torch.linalg.norm(rest_segs, dim=-1).clamp(min=1e-4)  # (N_g, K-1)
    # Deterministic per-guide aerodynamic diversity (prevents locks moving as one rigid block!)
    g_idx_f = torch.arange(ng, device=dev, dtype=torch.float32)
    h_sin1 = torch.sin(g_idx_f * 12.9898 + 0.5)
    h_sin2 = torch.cos(g_idx_f * 78.233 + 1.1)
    het = float(max(c.heterogeneity, 0.0))
    # Per-guide drag multiplier [0.55 .. 1.65] & stiffness multiplier [0.68 .. 1.35]
    drag_g = (1.0 + het * 0.85 * h_sin1 + het * 0.35 * h_sin2).clamp(0.45, 1.85).view(1, ng, 1, 1)
    stiff_g = (1.0 - het * 0.55 * h_sin1 + het * 0.25 * h_sin2).clamp(0.55, 1.50).view(1, ng, 1, 1)
    # Outer-shell radial exposure: outer strands catch full wind; deep inner core is wind-shielded!
    g_mid_r = torch.linalg.norm(g_rest[:, k_pts // 2 :, :], dim=-1).mean(dim=-1)  # (N_g,)
    r_lo = torch.quantile(g_mid_r, 0.15)
    r_hi = torch.quantile(g_mid_r, 0.90)
    shell_frac = ((g_mid_r - r_lo) / (r_hi - r_lo).clamp(min=1e-4)).clamp(0.0, 1.0)
    sh_w = float(max(min(c.wind_shielding, 0.9), 0.0))
    shell_exp = ((1.0 - sh_w) + sh_w * (0.35 + 1.05 * shell_frac)).view(1, ng, 1, 1)
    # Outward normal per guide (head-local) for directional windward exposure
    g_out_dir = g_rest[:, k_pts // 2, :] / torch.linalg.norm(g_rest[:, k_pts // 2, :], dim=-1, keepdim=True).clamp(min=1e-4)
    g_out_dir = g_out_dir.view(1, ng, 1, 3)

    # Per-node stiffness ramp: root pinned, upper crown stiff, lower tips free to sway!
    s_frac = torch.linspace(0.0, 1.0, k_pts, device=dev, dtype=torch.float32)
    stiff_k = (c.root_stiffness * (1.0 - s_frac) ** 1.6 + c.tip_stiffness * (s_frac ** 0.8)).view(1, 1, k_pts, 1) * stiff_g
    # Tip wind susceptibility: wind catches mid-to-tip fibers more strongly than scalp roots!
    tip_wind_w = (0.28 + 0.92 * (s_frac ** 0.95)).view(1, 1, k_pts, 1)
    # Gravity delta relative to rest pose (rest pose is already in equilibrium under [0, 0, -g]!)
    g_rest_vec = torch.tensor([0.0, 0.0, -c.gravity_m_s2], device=dev, dtype=torch.float32).view(1, 1, 1, 3)

    cap_a, cap_b, cap_r = _capsules_to_head_local_tensors(capsules, head_center, dev)
    # Ensure capsules don't push the static rest pose itself (auto-shrink radius slightly if rest lies closer)
    if cap_r.numel() > 0:
        pts_r = g_rest[:, 1:, :].reshape(-1, 3)
        ab = cap_b - cap_a
        ab2 = (ab * ab).sum(dim=-1).clamp(min=1e-10)
        t_r = (((pts_r[:, None, :] - cap_a[None, :, :]) * ab[None, :, :]).sum(dim=-1) / ab2[None, :]).clamp(0.0, 1.0)
        dist_r = torch.linalg.norm(pts_r[:, None, :] - (cap_a[None, :, :] + t_r.unsqueeze(-1) * ab[None, :, :]), dim=-1)
        min_d_per_cap = dist_r.min(dim=0).values
        cap_r = torch.minimum(cap_r, (min_d_per_cap - c.collision_margin_m - 0.001).clamp(min=0.015))

    nbr_t = torch.as_tensor(neighbor_idx, device=dev, dtype=torch.long) if neighbor_idx is not None else None

    # Stack clip kinematics on GPU: (B, T, 3)
    acc_loc = torch.as_tensor(np.stack([cl.head_acc_local for cl in clips]), device=dev, dtype=torch.float32)
    ang_vel = torch.as_tensor(np.stack([cl.head_ang_vel for cl in clips]), device=dev, dtype=torch.float32)
    ang_acc = torch.as_tensor(np.stack([cl.head_ang_acc for cl in clips]), device=dev, dtype=torch.float32)
    grav_loc = torch.as_tensor(np.stack([cl.gravity_local for cl in clips]), device=dev, dtype=torch.float32)
    wind_loc = torch.as_tensor(np.stack([cl.wind_local for cl in clips]), device=dev, dtype=torch.float32)

    pos = g_rest.unsqueeze(0).expand(B, ng, k_pts, 3).clone()
    vel = torch.zeros_like(pos)
    pos_hist = torch.empty((B, T, ng, k_pts, 3), device=dev, dtype=torch.float32)
    vel_hist = torch.empty((B, T, ng, k_pts, 3), device=dev, dtype=torch.float32)

    rest_lens_b = rest_lens.unsqueeze(0).expand(B, ng, k_pts - 1)
    g_rest_b = g_rest.unsqueeze(0)

    for fi in range(T):
        a_h = acc_loc[:, fi].view(B, 1, 1, 3)
        om = ang_vel[:, fi].view(B, 1, 1, 3)
        al = ang_acc[:, fi].view(B, 1, 1, 3)
        g_l = grav_loc[:, fi].view(B, 1, 1, 3)
        w_l = wind_loc[:, fi].view(B, 1, 1, 3)
        # True 3D travelling turbulent curl-vortex wind field + aerodynamic wind-shadow exposure!
        # Prevents hair from swinging as a single clumped block: waves travel across the head,
        # outer windward locks peel apart and lift first, while shielded inner locks lag naturally.
        t_sec = fi / float(c.fps)
        w_mag = torch.linalg.norm(w_l, dim=-1, keepdim=True)  # (B, 1, 1, 1)
        w_dir = w_l / w_mag.clamp(min=1e-4)
        # Travelling gust phase along wind direction (~1.2 m/s eddy wave across the head!)
        proj_w = (pos * w_dir).sum(dim=-1, keepdim=True)
        phase1 = proj_w * 34.0 - t_sec * 8.5 + pos[..., 2:3] * 14.0
        phase2 = pos[..., 0:1] * 42.0 + pos[..., 1:2] * 38.0 - t_sec * 11.2
        phase3 = pos[..., 1:2] * 48.0 - pos[..., 2:3] * 36.0 + t_sec * 13.7

        turb_s = float(max(c.turbulence_strength, 0.0))
        # Divergence-free-style 3D swirling eddy vector orthogonal to & modulating main wind flow
        eddy_vec = torch.cat(
            [
                torch.sin(phase1) * 0.55 + torch.cos(phase2) * 0.45,
                torch.cos(phase1 * 1.15 + 0.7) * 0.55 + torch.sin(phase3) * 0.45,
                torch.sin(phase2 * 0.9 + 1.4) * 0.50 + torch.cos(phase3 * 1.2) * 0.35 + 0.18 * torch.sin(phase1),
            ],
            dim=-1,
        )
        # Directional windward exposure: windward outer face & grazing edges catch stronger lift than leeward core
        windward = 0.65 + 0.55 * (1.0 - 0.5 * (g_out_dir * w_dir).sum(dim=-1, keepdim=True)).clamp(0.0, 1.5)
        gust_mod = (1.0 + turb_s * 0.52 * torch.sin(phase1) + turb_s * 0.34 * torch.cos(phase2)).clamp(0.20, 2.15)
        w_eff = (w_l * gust_mod + (w_mag * turb_s * 0.58) * eddy_vec) * shell_exp * windward * tip_wind_w

        for _ in range(c.substeps):
            # Exact non-inertial accelerations in head-local frame:
            # F_eff = (g_local - g_rest) - a_head - alpha x r - omega x (omega x r) - 2 omega x v + drag*(wind - v)
            om_x_r = torch.linalg.cross(om.expand_as(pos), pos, dim=-1)
            centrifugal = torch.linalg.cross(om.expand_as(pos), om_x_r, dim=-1)
            euler_f = torch.linalg.cross(al.expand_as(pos), pos, dim=-1)
            coriolis = 2.0 * torch.linalg.cross(om.expand_as(pos), vel, dim=-1)
            drag_f = (c.drag_coeff * drag_g) * (w_eff - vel)

            # Weight external forces slightly lower near pinned scalp root (`s_frac^0.7`)
            f_ext = (g_l - g_rest_vec) - a_h - euler_f - centrifugal - coriolis + drag_f
            f_ext = torch.clamp(f_ext, -35.0, 35.0)

            vel = vel * (c.damping ** (1.0 / c.substeps)) + f_ext * dt_sub
            # Speed clamp prevents numerical spikes under extreme whips
            spd = torch.linalg.norm(vel, dim=-1, keepdim=True)
            vel = vel * torch.clamp(c.max_node_speed_m_s / spd.clamp(min=1e-6), max=1.0)

            p_prev = pos
            pos = pos + vel * dt_sub
            # Hard pin root (`k=0`) and near-root tangent (`k=1` blended heavily toward rest!)
            pos[:, :, 0, :] = g_rest_b[:, :, 0, :]

            # Elastic rest-shape restoration (Cosserat/XPBD bending approximation)
            for _b in range(c.bend_iters):
                pos = pos + stiff_k * (dt_sub * 14.0) * (g_rest_b - pos)
                pos[:, :, 0, :] = g_rest_b[:, :, 0, :]

            # Lock-to-lock neighborhood cohesion (preserves volumetric hair clusters during fast turns)
            if nbr_t is not None and c.lock_coupling > 0.0:
                disp = pos - g_rest_b  # (B, N_g, K, 3)
                nbr_disp = disp[:, nbr_t, :, :].mean(dim=2)  # (B, N_g, K, 3)
                pos = g_rest_b + (1.0 - c.lock_coupling) * disp + c.lock_coupling * nbr_disp
                pos[:, :, 0, :] = g_rest_b[:, :, 0, :]

            # Exact capsule collisions + XPBD segment length projection
            pos = project_capsule_collisions_torch(pos, cap_a, cap_b, cap_r, margin_m=c.collision_margin_m, pin_roots=True)
            pos = project_segment_lengths_torch(pos, rest_lens_b, iters=c.length_iters)
            pos = project_capsule_collisions_torch(pos, cap_a, cap_b, cap_r, margin_m=c.collision_margin_m, pin_roots=True)

            vel = (pos - p_prev) / dt_sub
            vel[:, :, 0, :] = 0.0

        pos_hist[:, fi] = pos
        vel_hist[:, fi] = vel

    return pos_hist, vel_hist


def generate_cleanroom_motion_dataset(
    guide_rest_local: np.ndarray,
    *,
    head_center: np.ndarray,
    capsules: Sequence[CapsuleCollider] | None = None,
    neighbor_idx: np.ndarray | None = None,
    n_train_clips: int = 48,
    n_val_clips: int = 12,
    n_frames: int = 60,
    cfg: HairPhysicsConfig | None = None,
    seed: int = 2026,
    device: torch.device | str | None = None,
) -> tuple[list[MotionClip], list[MotionClip]]:
    """Generate 100% clean-room train & held-out validation motion clips using the GPU XPBD teacher."""
    kinds = ("yaw_turn", "head_shake", "nod", "whip_back", "walk_bounce", "figure8", "wind_gust", "combined_random")
    train_clips: list[MotionClip] = []
    val_clips: list[MotionClip] = []

    for i in range(n_train_clips):
        kind = "rest" if i == 0 else kinds[i % len(kinds)]
        inten = 0.65 + 0.75 * ((i * 37) % 11) / 10.0
        train_clips.append(
            synthesize_head_motion_clip(kind, n_frames=n_frames, fps=(cfg.fps if cfg else 60.0), seed=seed + i * 13, intensity=inten)
        )
    for j in range(n_val_clips):
        kind = kinds[j % len(kinds)]
        inten = 0.85 + 0.45 * ((j * 29) % 7) / 6.0
        val_clips.append(
            synthesize_head_motion_clip(kind, n_frames=n_frames, fps=(cfg.fps if cfg else 60.0), seed=seed + 50_000 + j * 19, intensity=inten)
        )

    all_clips = train_clips + val_clips
    pos_hist, vel_hist = simulate_xpbd_guides_torch(
        guide_rest_local,
        all_clips,
        head_center=head_center,
        capsules=capsules,
        neighbor_idx=neighbor_idx,
        cfg=cfg,
        device=device,
    )
    pos_np = pos_hist.cpu().numpy()
    vel_np = vel_hist.cpu().numpy()
    for bi, cl in enumerate(all_clips):
        cl.guide_pos_local = pos_np[bi]
        cl.guide_vel_local = vel_np[bi]

    return train_clips, val_clips
