"""Compact Volumetric Hair Mesh (`.cbhair`) & GPU On-the-Fly 100,000-Strand Expander.

Inspired by on-the-fly GPU Hair Mesh rendering principles (compact volumetric guide storage
with continuous GPU strand expansion and width-compensated LOD), implemented 100% clean-room
in PyTorch + NumPy:
  - A full 100,000-strand hairstyle is stored as a compact quantized guide cage (`N_g` guides
    × `K` control stations in `int16` local millimeters + per-guide side/clump/curl metadata
    + lightweight scalp triangle patch table), taking ~20-55 KB on disk (`.cbhair`).
  - At runtime, `expand_guides_to_strands_torch(...)` expands either the rest guides OR
    dynamically animated guides (from `HairMotionNet` / XPBD) deterministically into up to
    100,000+ explicit 3D strands on GPU in a few milliseconds, with exact `d_head = 0.0 mm`
    scalp root locking, same-side parting isolation, hierarchical lock clumping, coherent
    multi-frequency wave/curl offsets, and screen-space LOD width compensation.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

CBHAIR_MAGIC = b"CBHR"
CBHAIR_VERSION = 1


@dataclass
class CompactHairMesh:
    """Compact, quantized guide-strand hair mesh capable of deterministic 100k-strand expansion.

    Attributes:
        guide_rest: `(N_g, K, 3)` float32 head-local rest positions (meters, relative to `head_center`).
        guide_side: `(N_g,)` int8 parting side (`-1`, `0`, `+1`) so bangs/part never interpolate across the part line.
        guide_clump: `(N_g,)` float32 per-lock clump tightness in `[0.0, 1.0]`.
        guide_curl_amp: `(N_g,)` float32 per-lock wave/curl amplitude (meters).
        guide_curl_freq: `(N_g,)` float32 per-lock wave cycles along strand.
        guide_melanin_shift: `(N_g,)` float32 per-lock subtle melanin/brightness offset in `[-0.15, +0.15]`.
        head_center: `(3,)` float32 world-space head pivot (meters).
        scalp_tri_verts: `(S_v, 3)` float32 head-local vertices of hair-bearing scalp cap patch.
        scalp_tri_faces: `(S_f, 3)` int32 triangle indices into `scalp_tri_verts`.
        scalp_tri_weights: `(S_f,)` float32 area/hairline sampling probability weights.
        part_x_local: float parting X coordinate in head-local meters.
        sweep_sign: float forehead sweep sign (`-1.0` or `+1.0`).
        root_radius_m: float hero base strand radius at root (meters, ~90-110 um for 100k strands).
        tip_radius_m: float hero strand radius at tip (meters, ~25-40 um).
        default_n_strands: int canonical hero strand count (default `100_000`).
        seed: int deterministic PRNG seed for GPU child root & phase generation.
        metadata: dict free-form palette / character metadata.
    """

    guide_rest: np.ndarray
    guide_side: np.ndarray
    guide_clump: np.ndarray
    guide_curl_amp: np.ndarray
    guide_curl_freq: np.ndarray
    guide_melanin_shift: np.ndarray
    head_center: np.ndarray
    scalp_tri_verts: np.ndarray
    scalp_tri_faces: np.ndarray
    scalp_tri_weights: np.ndarray
    part_x_local: float = 0.036
    sweep_sign: float = -1.0
    root_radius_m: float = 0.000105
    tip_radius_m: float = 0.000032
    default_n_strands: int = 100_000
    seed: int = 2026
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_guides(self) -> int:
        return int(self.guide_rest.shape[0])

    @property
    def n_guide_pts(self) -> int:
        return int(self.guide_rest.shape[1])

    def guide_neighbor_indices(self, k: int = 4) -> np.ndarray:
        """Compute `(N_g, k)` spatial neighbor guide indices on the scalp (preferring same side)."""
        roots = self.guide_rest[:, 0, :].astype(np.float64)
        ng = len(roots)
        k_eff = min(max(k, 1), max(ng - 1, 1))
        out = np.zeros((ng, k_eff), dtype=np.int64)
        # Penalize cross-part connections strongly so lock coupling respects the part line
        feat = np.column_stack([roots, self.guide_side.astype(np.float64) * 0.06])
        tree = cKDTree(feat)
        _, nn = tree.query(feat, k=min(k_eff + 1, ng))
        if nn.ndim == 1:
            nn = nn[:, None]
        for i in range(ng):
            nbrs = [int(j) for j in nn[i] if int(j) != i][:k_eff]
            while len(nbrs) < k_eff:
                nbrs.append(i)
            out[i] = nbrs
        return out


@dataclass
class ScalpChildBinding:
    """Precomputed deterministic binding table mapping `N_strands` scalp roots onto `N_g` guides.

    Because the binding depends ONLY on the static rest scalp topology and guide roots, it is
    built once per character (or generated procedurally on-the-fly from `seed`) and reused
    every animation frame at zero cost when expanding animated guides to 100,000 strands.
    """

    child_roots_local: torch.Tensor   # (N, 3) float32 head-local scalp roots (d_head == 0.0mm)
    guide_idx: torch.Tensor           # (N, 3) int64 indices of 3 nearest same-side guides
    guide_weights: torch.Tensor       # (N, 3) float32 normalized interpolation weights
    clump_strength: torch.Tensor      # (N,) float32 per-strand clump attraction
    jitter_dir: torch.Tensor          # (N, 3) float32 unit coherent strand offset direction
    jitter_amp: torch.Tensor          # (N,) float32 per-strand separation / flyaway amplitude (m)
    wave_phase: torch.Tensor          # (N,) float32 deterministic strand wave phase
    wave_amp: torch.Tensor            # (N,) float32 deterministic strand micro-wave amplitude (m)
    wave_freq: torch.Tensor           # (N,) float32 deterministic strand micro-wave cycles
    melanin_var: torch.Tensor         # (N,) float32 per-strand subtle brightness/melanin variation
    root_uv: torch.Tensor             # (N, 2) float32 normalized spherical scalp root coordinates
    is_flyaway: torch.Tensor          # (N,) bool flyaway indicator
    haar_alpha: torch.Tensor | None = None   # (N,) float32 HAAR Eq. 4 tangent-coherence lock isolation alpha
    follicle_id: torch.Tensor | None = None  # (N,) int64 SAFE-Hair persistent canonical follicle ID
    macro_lock_id: torch.Tensor | None = None     # (N,) int64 K-means macro-lock family ID (shared wave/clump lane)
    macro_lock_guide: torch.Tensor | None = None  # (N,) int64 representative centerline guide for this macro-lock
    stratum_id: torch.Tensor | None = None        # (N,) int8 volumetric loft layer: 0=Core, 1=Mid, 2=Canopy, 3=Halo
    volume_depth: torch.Tensor | None = None      # (N,) float32 [0.18..0.98] radial depth fraction (0=inner, 1=outer)
    loft_m: torch.Tensor | None = None            # (N,) float32 volumetric outward loft allowance (meters)
    ribbon_angle: torch.Tensor | None = None      # (N,) float32 deterministic angle around elliptical ribbon cross-section
    tip_feather_scale: torch.Tensor | None = None # (N,) float32 [0.89..1.00] edge-feathered tip arc-length fraction
    inner_ao: torch.Tensor | None = None          # (N,) float32 [0.70..1.00] internal volume ambient occlusion factor

    @property
    def n_strands(self) -> int:
        return int(self.child_roots_local.shape[0])

    def to(self, device: torch.device | str) -> "ScalpChildBinding":
        def _mv(x: torch.Tensor | None) -> torch.Tensor | None:
            return x.to(device) if x is not None else None

        return ScalpChildBinding(
            child_roots_local=self.child_roots_local.to(device),
            guide_idx=self.guide_idx.to(device),
            guide_weights=self.guide_weights.to(device),
            clump_strength=self.clump_strength.to(device),
            jitter_dir=self.jitter_dir.to(device),
            jitter_amp=self.jitter_amp.to(device),
            wave_phase=self.wave_phase.to(device),
            wave_amp=self.wave_amp.to(device),
            wave_freq=self.wave_freq.to(device),
            melanin_var=self.melanin_var.to(device),
            root_uv=self.root_uv.to(device),
            is_flyaway=self.is_flyaway.to(device),
            haar_alpha=_mv(self.haar_alpha),
            follicle_id=_mv(self.follicle_id),
            macro_lock_id=_mv(self.macro_lock_id),
            macro_lock_guide=_mv(self.macro_lock_guide),
            stratum_id=_mv(self.stratum_id),
            volume_depth=_mv(self.volume_depth),
            loft_m=_mv(self.loft_m),
            ribbon_angle=_mv(self.ribbon_angle),
            tip_feather_scale=_mv(self.tip_feather_scale),
            inner_ao=_mv(self.inner_ao),
        )


def _resample_polylines_linear(curves: np.ndarray, target_pts: int) -> np.ndarray:
    """Vectorized arc-length-uniform resampling of `(N, P, 3)` curves to `(N, target_pts, 3)`."""
    n, p, _ = curves.shape
    if p == target_pts:
        return curves.astype(np.float32, copy=True)
    seg = np.linalg.norm(curves[:, 1:, :] - curves[:, :-1, :], axis=-1)
    arc = np.concatenate([np.zeros((n, 1), dtype=np.float64), np.cumsum(seg, axis=1)], axis=1)
    total = np.maximum(arc[:, -1:], 1e-8)
    s_norm = arc / total
    t_dst = np.linspace(0.0, 1.0, target_pts, dtype=np.float64)
    out = np.empty((n, target_pts, 3), dtype=np.float32)
    for i in range(n):
        for c in range(3):
            out[i, :, c] = np.interp(t_dst, s_norm[i], curves[i, :, c])
    return out


def build_compact_hair_mesh(
    guides_world: np.ndarray,
    head_center: np.ndarray,
    scalp_verts_world: np.ndarray,
    scalp_faces: np.ndarray,
    *,
    guide_side: np.ndarray | None = None,
    guide_clump: np.ndarray | None = None,
    guide_curl_amp: np.ndarray | None = None,
    guide_curl_freq: np.ndarray | None = None,
    guide_melanin_shift: np.ndarray | None = None,
    scalp_weights: np.ndarray | None = None,
    n_guide_pts: int = 16,
    part_x_local: float = 0.036,
    sweep_sign: float = -1.0,
    root_radius_m: float = 0.000105,
    tip_radius_m: float = 0.000032,
    default_n_strands: int = 100_000,
    seed: int = 2026,
    metadata: dict[str, Any] | None = None,
) -> CompactHairMesh:
    """Build a compact `CompactHairMesh` from explicit world-space guide strands + scalp patch."""
    hc = np.asarray(head_center, dtype=np.float32).reshape(3)
    g_w = np.asarray(guides_world, dtype=np.float64)
    if g_w.ndim != 3 or g_w.shape[2] != 3:
        raise ValueError(f"guides_world must have shape (N_g, P, 3), got {g_w.shape}")

    g_local = (g_w - hc[None, None, :]).astype(np.float32)
    g_res = _resample_polylines_linear(g_local, int(n_guide_pts))
    ng = len(g_res)

    if guide_side is None:
        roots = g_res[:, 0, :]
        is_front = roots[:, 1] < 0.030
        g_side = np.where(is_front, np.where(roots[:, 0] >= part_x_local, 1, -1), 0).astype(np.int8)
    else:
        g_side = np.asarray(guide_side, dtype=np.int8).reshape(ng)

    rng = np.random.default_rng(seed)
    # Stronger organic layered S-wave clumping on posterior/lower bob guides (matches layered bob waves!)
    is_back = (g_res[:, 0, 1] > -0.015).astype(np.float32)
    g_clump = np.asarray(guide_clump, dtype=np.float32).reshape(ng) if guide_clump is not None else rng.uniform(0.32, 0.56, size=ng).astype(np.float32)
    g_curl_amp = np.asarray(guide_curl_amp, dtype=np.float32).reshape(ng) if guide_curl_amp is not None else (rng.uniform(0.0022, 0.0052, size=ng) * (0.70 + 0.65 * is_back)).astype(np.float32)
    g_curl_freq = np.asarray(guide_curl_freq, dtype=np.float32).reshape(ng) if guide_curl_freq is not None else rng.uniform(1.4, 2.5, size=ng).astype(np.float32)
    g_mel = np.asarray(guide_melanin_shift, dtype=np.float32).reshape(ng) if guide_melanin_shift is not None else rng.uniform(-0.11, 0.11, size=ng).astype(np.float32)

    sv_all = np.asarray(scalp_verts_world, dtype=np.float32).reshape(-1, 3)
    sf_all = np.asarray(scalp_faces, dtype=np.int32).reshape(-1, 3)
    # Compact vertex buffer strictly to triangles referenced by `scalp_faces` (shrinks `.cbhair` massively!)
    used_v = np.unique(sf_all.ravel())
    remap = np.full(len(sv_all), -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    sv_compact = (sv_all[used_v] - hc[None, :]).astype(np.float32)
    sf_compact = remap[sf_all].astype(np.int32)

    if scalp_weights is None:
        p0 = sv_compact[sf_compact[:, 0]]
        p1 = sv_compact[sf_compact[:, 1]]
        p2 = sv_compact[sf_compact[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        sw = np.maximum(areas, 1e-9).astype(np.float32)
        sw /= float(sw.sum())
    else:
        sw = np.asarray(scalp_weights, dtype=np.float32).reshape(len(sf_compact))
        sw = np.maximum(sw, 1e-9)
        sw /= float(sw.sum())

    return CompactHairMesh(
        guide_rest=g_res,
        guide_side=g_side,
        guide_clump=g_clump,
        guide_curl_amp=g_curl_amp,
        guide_curl_freq=g_curl_freq,
        guide_melanin_shift=g_mel,
        head_center=hc,
        scalp_tri_verts=sv_compact,
        scalp_tri_faces=sf_compact,
        scalp_tri_weights=sw,
        part_x_local=float(part_x_local),
        sweep_sign=float(sweep_sign),
        root_radius_m=float(root_radius_m),
        tip_radius_m=float(tip_radius_m),
        default_n_strands=int(default_n_strands),
        seed=int(seed),
        metadata=dict(metadata or {}),
    )


def save_compact_hair_mesh(mesh: CompactHairMesh, path: str | Path) -> dict[str, Any]:
    """Serialize `CompactHairMesh` into a quantized zlib-compressed `.cbhair` binary (~20-55 KB).

    Quantizes guide positions and scalp vertices into 16-bit signed integers scaled to the
    exact bounding half-extent (~0.01 mm precision!), mirroring compact GPU Hair Mesh layouts.
    """
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    g_abs_max = max(float(np.max(np.abs(mesh.guide_rest))), 0.05)
    g_scale = g_abs_max / 32767.0
    g_q = np.clip(np.rint(mesh.guide_rest / g_scale), -32767, 32767).astype(np.int16)

    # Compact scalp anchor sub-mesh (optional quantized storage; cap triangle count cleanly if huge)
    sv = mesh.scalp_tri_verts
    sf = mesh.scalp_tri_faces
    sw = mesh.scalp_tri_weights
    s_abs_max = max(float(np.max(np.abs(sv))) if len(sv) else 0.1, 0.05)
    s_scale = s_abs_max / 32767.0
    sv_q = np.clip(np.rint(sv / s_scale), -32767, 32767).astype(np.int16)
    sf_u16 = sf.astype(np.uint16) if len(sv) < 65535 else sf.astype(np.uint32)
    sw_u16 = np.clip(np.rint((sw / max(float(sw.max()), 1e-12)) * 65535.0), 1, 65535).astype(np.uint16)

    # Pack per-guide attributes compactly as uint8 / int8 (4 bytes/guide!)
    clump_u8 = np.clip(np.rint(mesh.guide_clump * 255.0), 0, 255).astype(np.uint8)
    curl_a_u8 = np.clip(np.rint((mesh.guide_curl_amp / 0.015) * 255.0), 0, 255).astype(np.uint8)
    curl_f_u8 = np.clip(np.rint((mesh.guide_curl_freq / 6.0) * 255.0), 0, 255).astype(np.uint8)
    mel_i8 = np.clip(np.rint((mesh.guide_melanin_shift / 0.25) * 127.0), -127, 127).astype(np.int8)

    header = {
        "n_guides": mesh.n_guides,
        "n_guide_pts": mesh.n_guide_pts,
        "g_scale": g_scale,
        "n_scalp_v": int(len(sv)),
        "n_scalp_f": int(len(sf)),
        "s_scale": s_scale,
        "sf_dtype": "u16" if sf_u16.dtype == np.uint16 else "u32",
        "head_center": [float(x) for x in mesh.head_center],
        "part_x_local": float(mesh.part_x_local),
        "sweep_sign": float(mesh.sweep_sign),
        "root_radius_m": float(mesh.root_radius_m),
        "tip_radius_m": float(mesh.tip_radius_m),
        "default_n_strands": int(mesh.default_n_strands),
        "seed": int(mesh.seed),
        "metadata": mesh.metadata,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    # Delta-encode along each guide strand before zlib compression for dramatic entropy reduction!
    g_delta = g_q.copy()
    g_delta[:, 1:, :] = g_q[:, 1:, :] - g_q[:, :-1, :]

    payload_raw = b"".join(
        [
            g_delta.tobytes(),
            mesh.guide_side.astype(np.int8).tobytes(),
            clump_u8.tobytes(),
            curl_a_u8.tobytes(),
            curl_f_u8.tobytes(),
            mel_i8.tobytes(),
            sv_q.tobytes(),
            sf_u16.tobytes(),
            sw_u16.tobytes(),
        ]
    )
    payload_z = zlib.compress(payload_raw, level=9)
    blob = CBHAIR_MAGIC + struct.pack("<HI", CBHAIR_VERSION, len(hdr_bytes)) + hdr_bytes + payload_z
    out_p.write_bytes(blob)

    # Measure guide-only footprint (equivalent to Yuksel's hair-mesh buffer excluding optional scalp mesh)
    guide_only_z = len(
        zlib.compress(
            g_delta.tobytes()
            + mesh.guide_side.astype(np.int8).tobytes()
            + clump_u8.tobytes()
            + curl_a_u8.tobytes()
            + curl_f_u8.tobytes()
            + mel_i8.tobytes(),
            level=9,
        )
    )
    return {
        "path": str(out_p),
        "total_bytes": int(len(blob)),
        "total_kb": round(len(blob) / 1024.0, 2),
        "guide_cage_kb": round(guide_only_z / 1024.0, 2),
        "n_guides": mesh.n_guides,
        "n_guide_pts": mesh.n_guide_pts,
        "default_n_strands": mesh.default_n_strands,
    }


def load_compact_hair_mesh(path: str | Path) -> CompactHairMesh:
    """Deserialize a `.cbhair` compact binary back into a `CompactHairMesh`."""
    raw = Path(path).read_bytes()
    if raw[:4] != CBHAIR_MAGIC:
        raise ValueError(f"Invalid .cbhair magic in {path}")
    ver, hdr_len = struct.unpack("<HI", raw[4:10])
    if ver != CBHAIR_VERSION:
        raise ValueError(f"Unsupported .cbhair version {ver}")
    hdr = json.loads(raw[10 : 10 + hdr_len].decode("utf-8"))
    payload = zlib.decompress(raw[10 + hdr_len :])

    ng = int(hdr["n_guides"])
    kp = int(hdr["n_guide_pts"])
    nsv = int(hdr["n_scalp_v"])
    nsf = int(hdr["n_scalp_f"])
    off = 0

    def _take(n_bytes: int, dtype: np.dtype) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(payload, dtype=dtype, count=n_bytes // np.dtype(dtype).itemsize, offset=off).copy()
        off += n_bytes
        return arr

    g_delta = _take(ng * kp * 3 * 2, np.int16).reshape(ng, kp, 3)
    g_q = np.cumsum(g_delta.astype(np.int32), axis=1).astype(np.int16)
    guide_rest = (g_q.astype(np.float32) * float(hdr["g_scale"])).astype(np.float32)

    guide_side = _take(ng, np.int8)
    guide_clump = (_take(ng, np.uint8).astype(np.float32) / 255.0).astype(np.float32)
    guide_curl_amp = (_take(ng, np.uint8).astype(np.float32) / 255.0 * 0.015).astype(np.float32)
    guide_curl_freq = (_take(ng, np.uint8).astype(np.float32) / 255.0 * 6.0).astype(np.float32)
    guide_mel = (_take(ng, np.int8).astype(np.float32) / 127.0 * 0.25).astype(np.float32)

    sv_q = _take(nsv * 3 * 2, np.int16).reshape(nsv, 3)
    scalp_verts = (sv_q.astype(np.float32) * float(hdr["s_scale"])).astype(np.float32)
    sf_dt = np.uint16 if hdr.get("sf_dtype", "u16") == "u16" else np.uint32
    scalp_faces = _take(nsf * 3 * np.dtype(sf_dt).itemsize, sf_dt).reshape(nsf, 3).astype(np.int32)
    sw_u16 = _take(nsf * 2, np.uint16).astype(np.float32)
    scalp_weights = (sw_u16 / max(float(sw_u16.sum()), 1e-8)).astype(np.float32)

    return CompactHairMesh(
        guide_rest=guide_rest,
        guide_side=guide_side,
        guide_clump=guide_clump,
        guide_curl_amp=guide_curl_amp,
        guide_curl_freq=guide_curl_freq,
        guide_melanin_shift=guide_mel,
        head_center=np.asarray(hdr["head_center"], dtype=np.float32),
        scalp_tri_verts=scalp_verts,
        scalp_tri_faces=scalp_faces,
        scalp_tri_weights=scalp_weights,
        part_x_local=float(hdr.get("part_x_local", 0.036)),
        sweep_sign=float(hdr.get("sweep_sign", -1.0)),
        root_radius_m=float(hdr.get("root_radius_m", 0.000105)),
        tip_radius_m=float(hdr.get("tip_radius_m", 0.000032)),
        default_n_strands=int(hdr.get("default_n_strands", 100_000)),
        seed=int(hdr.get("seed", 2026)),
        metadata=dict(hdr.get("metadata", {})),
    )


def compute_haar_tangent_alpha(guide_rest: np.ndarray, knn_idx: np.ndarray) -> np.ndarray:
    """Compute strand-length tangent cosine-similarity lock isolation alpha (clean-room Hermite smoothstep).

    Measures pairwise cosine similarity `csim` along ALL segments between each child's `K` nearest
    guides (`knn_idx` of shape `(N, K)`) and maps diverging guides (`csim <= 0.55`) to `alpha = 1.0`
    (locking cleanly to the primary guide across parting lines and independent locks) and coherent
    parallel guides (`csim -> 1.0`) smoothly to `alpha -> 0.0` via `1 - smoothstep(0.55, 1.0, csim)`.
    """
    g = np.asarray(guide_rest, dtype=np.float32)  # (N_g, P, 3)
    segs = g[:, 1:, :] - g[:, :-1, :]
    tans = segs / np.maximum(np.linalg.norm(segs, axis=-1, keepdims=True), 1e-7)  # (N_g, S, 3)
    n_g = len(g)
    k = knn_idx.shape[1]
    # Precompute pairwise guide-to-guide mean tangent cosine similarity matrix (N_g, N_g) cleanly!
    # Flatten (S, 3) -> (3*S) unit-scaled dot product: exact mean cosine similarity across all S segments!
    n_seg = tans.shape[1]
    t_flat = tans.reshape(n_g, n_seg * 3)
    csim_mat = (t_flat @ t_flat.T) / float(max(n_seg, 1))
    csim_mat = np.clip(csim_mat, -1.0, 1.0)

    # Mean upper-triangular pairwise csim across the K neighbors for every child (vectorized!)
    pair_sum = np.zeros(len(knn_idx), dtype=np.float32)
    pair_cnt = 0
    for a in range(k):
        for b in range(a + 1, k):
            pair_sum += csim_mat[knn_idx[:, a], knn_idx[:, b]]
            pair_cnt += 1
    csim = np.clip(pair_sum / float(max(pair_cnt, 1)), 0.0, 1.0)
    t_sim = np.clip((csim - 0.55) / 0.45, 0.0, 1.0)
    alpha = 1.0 - (t_sim * t_sim * (3.0 - 2.0 * t_sim))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _cluster_macro_locks(
    guide_rest: np.ndarray,
    guide_side: np.ndarray,
    n_macro_locks: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically cluster same-side guides into `~n_macro_locks` coherent salon lock families.

    Returns `(guide_lock_id [N_g], guide_lock_center_idx [N_g])` where every guide in a macro-lock
    shares its representative centerline guide and coherent S-wave phase.
    """
    ng = len(guide_rest)
    if ng <= 1 or n_macro_locks <= 0:
        idx = np.arange(ng, dtype=np.int64)
        return idx, idx

    # Cluster on root + mid-strand + tip trajectory signature so co-flowing guides share one lock!
    p_mid = guide_rest[:, guide_rest.shape[1] // 2, :]
    p_tip = guide_rest[:, -1, :]
    feat = np.concatenate([guide_rest[:, 0, :] * 1.2, p_mid * 1.0, p_tip * 0.6], axis=1).astype(np.float64)

    lock_id = np.zeros(ng, dtype=np.int64)
    lock_rep = np.arange(ng, dtype=np.int64)
    next_lock = 0
    for s_val in (-1, 0, 1):
        pool = np.nonzero(guide_side == s_val)[0]
        if len(pool) == 0:
            continue
        k_s = max(1, min(len(pool), int(round(n_macro_locks * (len(pool) / float(ng))))))
        pts = feat[pool]
        # Deterministic k-means++ initialization + 12 Lloyd iterations
        centers = np.empty((k_s, pts.shape[1]), dtype=np.float64)
        c0 = int(rng.integers(0, len(pool)))
        centers[0] = pts[c0]
        d2 = np.sum((pts - centers[0:1]) ** 2, axis=1)
        for ci in range(1, k_s):
            p_sel = d2 / max(float(d2.sum()), 1e-12)
            idx_c = int(rng.choice(len(pool), p=p_sel))
            centers[ci] = pts[idx_c]
            d2 = np.minimum(d2, np.sum((pts - centers[ci : ci + 1]) ** 2, axis=1))
        lbl = np.zeros(len(pool), dtype=np.int64)
        for _ in range(12):
            dist_m = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            lbl = np.argmin(dist_m, axis=1)
            for ci in range(k_s):
                m = lbl == ci
                if np.any(m):
                    centers[ci] = pts[m].mean(axis=0)
        for ci in range(k_s):
            m = np.nonzero(lbl == ci)[0]
            if len(m) == 0:
                continue
            d_c = np.sum((pts[m] - centers[ci : ci + 1]) ** 2, axis=1)
            rep_global = int(pool[m[int(np.argmin(d_c))]])
            lock_id[pool[m]] = next_lock
            lock_rep[pool[m]] = rep_global
            next_lock += 1
    return lock_id, lock_rep


def build_scalp_child_binding(
    mesh: CompactHairMesh,
    *,
    n_strands: int | None = None,
    device: torch.device | str = "cpu",
    use_haar_clumping: bool = True,
    n_macro_locks: int = 80,
    enable_volumetric_clumping: bool = True,
    wave_amp_scale: float = 1.0,
    loft_scale: float = 1.0,
    tip_feather_max: float = 0.095,
) -> ScalpChildBinding:
    """Deterministically sample `n_strands` (default 100,000) scalp roots and bind each to same-side guides.

    Uses HAAR Eq. (4) strand-length tangent cosine similarity (`use_haar_clumping=True`) plus
    4-layer volumetric loft strata (Core/Mid/Canopy/Halo), K-means macro-lock wave coherence,
    flattened elliptical ribbon cross-sections, tip length feathering, and internal AO shading!
    """
    n_s = int(n_strands if n_strands is not None else mesh.default_n_strands)
    rng = np.random.default_rng(mesh.seed + 17)

    # 1. Sample `n_s` scalp roots directly on the hair-bearing scalp triangles (d_head == 0.0 mm!)
    n_tri = len(mesh.scalp_tri_faces)
    if n_tri > 0:
        probs = mesh.scalp_tri_weights.astype(np.float64)
        probs = probs / max(float(probs.sum()), 1e-12)
        chosen = rng.choice(n_tri, size=n_s, replace=True, p=probs)
        r1 = np.sqrt(rng.random(n_s))
        r2 = rng.random(n_s)
        b0 = (1.0 - r1).astype(np.float32)
        b1 = (r1 * (1.0 - r2)).astype(np.float32)
        b2 = (r1 * r2).astype(np.float32)
        f_sel = mesh.scalp_tri_faces[chosen]
        sv = mesh.scalp_tri_verts
        c_roots = (
            b0[:, None] * sv[f_sel[:, 0]]
            + b1[:, None] * sv[f_sel[:, 1]]
            + b2[:, None] * sv[f_sel[:, 2]]
        ).astype(np.float32)
    else:
        # Fallback if scalp patch omitted: jitter softly around guide roots
        g_idx_r = rng.integers(0, mesh.n_guides, size=n_s)
        c_roots = (
            mesh.guide_rest[g_idx_r, 0, :] + rng.normal(0.0, 0.004, size=(n_s, 3))
        ).astype(np.float32)

    # 2. Same-side guide lookup (`-1`, `0`, `+1`) inheriting the exact guide-side partition on the scalp
    g_roots = mesh.guide_rest[:, 0, :].astype(np.float64)
    g_side = mesh.guide_side
    full_tree = cKDTree(g_roots)
    _, nn1_g = full_tree.query(c_roots, k=1)
    c_side = g_side[nn1_g].astype(np.int8)

    k_nbr = 4 if mesh.n_guides >= 4 else min(3, mesh.n_guides)
    guide_idx = np.zeros((n_s, k_nbr), dtype=np.int64)
    guide_w = np.full((n_s, k_nbr), 1.0 / float(k_nbr), dtype=np.float32)

    for s_val in (-1, 0, 1):
        c_mask = np.nonzero(c_side == s_val)[0]
        if len(c_mask) == 0:
            continue
        g_pool = np.nonzero(g_side == s_val)[0]
        if len(g_pool) >= k_nbr:
            tree = cKDTree(g_roots[g_pool])
            dists, nn_loc = tree.query(c_roots[c_mask], k=k_nbr)
            nn_glob = g_pool[nn_loc]
        else:
            dists, nn_glob = full_tree.query(c_roots[c_mask], k=min(k_nbr, len(g_roots)))
            if nn_glob.ndim == 1:
                nn_glob = np.repeat(nn_glob[:, None], k_nbr, axis=1)
                dists = np.repeat(dists[:, None], k_nbr, axis=1)
        w = 1.0 / np.maximum(dists, 0.0015) ** 1.65
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        guide_idx[c_mask] = nn_glob
        guide_w[c_mask] = w.astype(np.float32)

    # 2b. HAAR Eq. (4) Strand-Length Tangent Cosine Similarity Lock Isolation:
    #     Replaces blind area-based blending with tangent-coherent lock binding!
    if use_haar_clumping and k_nbr >= 2:
        haar_a = compute_haar_tangent_alpha(mesh.guide_rest, guide_idx)
        w_eff = guide_w * (1.0 - haar_a[:, None])
        w_eff[:, 0] += haar_a
        w_eff /= np.maximum(w_eff.sum(axis=1, keepdims=True), 1e-8)
        guide_w = w_eff.astype(np.float32)
    else:
        haar_a = np.zeros(n_s, dtype=np.float32)

    # 3. Macro-Lock K-Means + 4-Layer Volumetric Loft Strata (Core/Mid/Canopy/Halo) + Coherent Ribbon Waves
    primary_g = guide_idx[:, 0]
    g_lock_id, g_lock_rep = _cluster_macro_locks(mesh.guide_rest, mesh.guide_side, int(n_macro_locks), rng)
    c_lock_id = g_lock_id[primary_g]
    c_lock_rep = g_lock_rep[primary_g]

    r_len = np.maximum(np.linalg.norm(c_roots, axis=1), 1e-6)
    az = np.arctan2(c_roots[:, 0], c_roots[:, 1]) / math.pi
    el = np.arcsin(np.clip(c_roots[:, 2] / r_len, -1.0, 1.0)) / (0.5 * math.pi)
    root_uv = np.stack([az, el], axis=1).astype(np.float32)

    # 4 Volumetric Loft Strata: Core (35%), Mid (35%), Canopy (22%), Halo (8%)
    roll = rng.random(n_s)
    stratum_id = np.where(roll < 0.35, 0, np.where(roll < 0.70, 1, np.where(roll < 0.92, 2, 3))).astype(np.int8)
    # Continuous volume_depth in [0.18..0.98] matching AnyHair depth stratification
    depth_base = np.array([0.22, 0.48, 0.76, 0.94], dtype=np.float32)[stratum_id]
    volume_depth = np.clip(depth_base + rng.uniform(-0.06, 0.06, size=n_s).astype(np.float32), 0.16, 0.98)

    # Stratum-dependent outward volumetric loft (m) and clump tightness:
    # Core hugs tightly (0mm, clump 0.90); Canopy/Halo loft outward (+4.5 / +7.5mm, clump 0.62 / 0.28)
    loft_lut = np.array([0.0, 0.0020, 0.0048, 0.0078], dtype=np.float32) * float(loft_scale)
    # Keep anterior forehead arch sleeker (0.45x loft) while giving sides/back rich salon body!
    is_front_root = (c_roots[:, 1] < -0.025).astype(np.float32)
    loft_m = (loft_lut[stratum_id] * rng.uniform(0.80, 1.20, size=n_s).astype(np.float32) * (1.0 - 0.50 * is_front_root)).astype(np.float32)

    stratum_clump = np.array([0.92, 0.80, 0.65, 0.30], dtype=np.float32)[stratum_id]
    clump_s = np.clip(
        mesh.guide_clump[primary_g] * stratum_clump * rng.uniform(0.88, 1.12, size=n_s).astype(np.float32),
        0.18,
        0.95,
    ).astype(np.float32)

    is_fly = (stratum_id == 3) & (rng.random(n_s) < 0.42)
    # Ribbon cross-section separation radius (mm): compact inside core, broader ribbon on canopy, delicate halo wisps
    sep_lut = np.array([0.0010, 0.0015, 0.0022, 0.0038], dtype=np.float32)
    jit_amp = np.where(
        is_fly,
        rng.uniform(0.0032, 0.0062, size=n_s),
        sep_lut[stratum_id] * rng.uniform(0.55, 1.35, size=n_s),
    ).astype(np.float32)
    jit_dir = rng.normal(0.0, 1.0, size=(n_s, 3)).astype(np.float32)
    jit_dir /= np.maximum(np.linalg.norm(jit_dir, axis=1, keepdims=True), 1e-6)

    # Golden-ratio stratified ribbon angle around each lock's elliptical cross-section
    ribbon_angle = ((np.arange(n_s, dtype=np.float64) * 2.399963229728653 + rng.uniform(0.0, 0.35, size=n_s)) % (2.0 * math.pi)).astype(np.float32)

    # Macro-lock coherent S-wave phase: shared per macro-lock + smooth root-UV harmonic field!
    n_locks_actual = int(g_lock_id.max()) + 1 if len(g_lock_id) else 1
    lock_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_locks_actual).astype(np.float32)
    lock_freq = rng.uniform(1.55, 2.25, size=n_locks_actual).astype(np.float32)
    uv_phase_field = (2.1 * az + 1.4 * el).astype(np.float32)
    wave_phase = (0.72 * lock_phase[c_lock_id] + 0.28 * uv_phase_field + rng.normal(0.0, 0.14, size=n_s).astype(np.float32)).astype(np.float32)

    # Wave amplitude: smooth sleek waves on forehead/front, richer layered S-waves on sides & back bob!
    is_back_c = np.clip((c_roots[:, 1] + 0.020) / 0.080, 0.0, 1.0).astype(np.float32)
    base_wave = np.maximum(mesh.guide_curl_amp[primary_g], 0.0022 + 0.0036 * is_back_c)
    wave_amp = (base_wave * float(wave_amp_scale) * rng.uniform(0.85, 1.15, size=n_s).astype(np.float32)).astype(np.float32)
    wave_freq = (lock_freq[c_lock_id] * rng.uniform(0.96, 1.04, size=n_s).astype(np.float32)).astype(np.float32)

    # Natural edge tip feathering: lock center strands reach 100% length; outer lock edges & Halo feather 3-10% shorter!
    rep_roots = mesh.guide_rest[c_lock_rep, 0, :]
    rad_in_lock = np.linalg.norm(c_roots - rep_roots, axis=1)
    rad_norm = np.clip(rad_in_lock / 0.022, 0.0, 1.0).astype(np.float32)
    feather_prob = np.where(stratum_id == 3, 0.72, 0.30 + 0.40 * rad_norm)
    do_feather = rng.random(n_s) < feather_prob
    tip_cut = np.where(
        do_feather,
        float(tip_feather_max) * (0.28 + 0.72 * rad_norm) * rng.uniform(0.5, 1.0, size=n_s).astype(np.float32),
        0.0,
    )
    tip_feather_scale = np.clip(1.0 - tip_cut, 0.88, 1.0).astype(np.float32)

    # Internal Ambient Occlusion (AnyHair formula: deep interior + rear neck cavity darker, outer canopy brighter!)
    rear_cav = np.clip((c_roots[:, 1] - 0.015) / 0.085, 0.0, 1.0).astype(np.float32) * (1.0 - volume_depth)
    inner_ao = np.clip(0.70 + 0.30 * volume_depth - 0.14 * rear_cav, 0.56, 1.0).astype(np.float32)

    # Lock-coherent melanin variation (adjacent strands in a lock share subtle warm/cool tone!)
    lock_mel = rng.uniform(-0.10, 0.10, size=n_locks_actual).astype(np.float32)
    mel_var = np.clip(
        0.55 * lock_mel[c_lock_id] + 0.45 * mesh.guide_melanin_shift[primary_g] + rng.normal(0.0, 0.025, size=n_s),
        -0.22,
        0.20,
    ).astype(np.float32)
    follicle_id = np.arange(n_s, dtype=np.int64)

    dev = torch.device(device)
    return ScalpChildBinding(
        child_roots_local=torch.from_numpy(c_roots).to(dev),
        guide_idx=torch.from_numpy(guide_idx).to(dev),
        guide_weights=torch.from_numpy(guide_w).to(dev),
        clump_strength=torch.from_numpy(clump_s).to(dev),
        jitter_dir=torch.from_numpy(jit_dir).to(dev),
        jitter_amp=torch.from_numpy(jit_amp).to(dev),
        wave_phase=torch.from_numpy(wave_phase).to(dev),
        wave_amp=torch.from_numpy(wave_amp).to(dev),
        wave_freq=torch.from_numpy(wave_freq).to(dev),
        melanin_var=torch.from_numpy(mel_var).to(dev),
        root_uv=torch.from_numpy(root_uv).to(dev),
        is_flyaway=torch.from_numpy(is_fly).to(dev),
        haar_alpha=torch.from_numpy(haar_a).to(dev),
        follicle_id=torch.from_numpy(follicle_id).to(dev),
        macro_lock_id=torch.from_numpy(c_lock_id).to(dev),
        macro_lock_guide=torch.from_numpy(c_lock_rep).to(dev),
        stratum_id=torch.from_numpy(stratum_id).to(dev),
        volume_depth=torch.from_numpy(volume_depth).to(dev),
        loft_m=torch.from_numpy(loft_m).to(dev),
        ribbon_angle=torch.from_numpy(ribbon_angle).to(dev),
        tip_feather_scale=torch.from_numpy(tip_feather_scale).to(dev),
        inner_ao=torch.from_numpy(inner_ao).to(dev),
    )


def _upsample_guides_catmull_torch(guides: torch.Tensor, target_pts: int) -> torch.Tensor:
    """Fast GPU cubic Catmull-Rom upsampling of `(N_g, K, 3)` guides to `(N_g, target_pts, 3)`."""
    ng, k, _ = guides.shape
    if k == target_pts:
        return guides
    # Parameterize uniformly in [0, K-1]
    u = torch.linspace(0.0, float(k - 1), target_pts, device=guides.device, dtype=guides.dtype)
    i1 = torch.clamp(torch.floor(u).long(), 0, k - 2)
    t = (u - i1.to(guides.dtype)).view(1, target_pts, 1)
    i0 = torch.clamp(i1 - 1, 0, k - 1)
    i2 = torch.clamp(i1 + 1, 0, k - 1)
    i3 = torch.clamp(i1 + 2, 0, k - 1)

    p0 = guides[:, i0, :]
    p1 = guides[:, i1, :]
    p2 = guides[:, i2, :]
    p3 = guides[:, i3, :]

    t2 = t * t
    t3 = t2 * t
    out_mid = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    if target_pts <= 2:
        return torch.cat([guides[:, 0:1, :], guides[:, -1:, :]], dim=1)
    return torch.cat([guides[:, 0:1, :], out_mid[:, 1:-1, :], guides[:, -1:, :]], dim=1)


def _compute_guide_swing_quaternions_torch(
    g_rest_up: torch.Tensor,
    g_dyn_up: torch.Tensor,
) -> torch.Tensor:
    """Compute per-station minimum-arc parallel-transport swing quaternions (AnyHair `xpbd.wgsl` GuidePoseStation).

    For each guide `g` and station `p`, rotates the rest tangent `t_rest[g, p]` onto dynamic tangent
    `t_dyn[g, p]` via minimum-arc quaternion `q_swing[g, p] = [w, x, y, z]`.
    """
    # Central-difference station tangents along curve
    def _tangents(pts: torch.Tensor) -> torch.Tensor:
        t0 = pts[:, 1:2, :] - pts[:, 0:1, :]
        tm = pts[:, 2:, :] - pts[:, :-2, :]
        t1 = pts[:, -1:, :] - pts[:, -2:-1, :]
        t_all = torch.cat([t0, tm, t1], dim=1)
        return t_all / torch.linalg.norm(t_all, dim=-1, keepdim=True).clamp(min=1e-7)

    a = _tangents(g_rest_up)
    b = _tangents(g_dyn_up)
    dot = (a * b).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    cross = torch.linalg.cross(a, b, dim=-1)
    q = torch.cat([1.0 + dot, cross], dim=-1)
    nrm = torch.linalg.norm(q, dim=-1, keepdim=True)
    # Anti-parallel fallback
    ident = torch.zeros_like(q)
    ident[..., 0] = 1.0
    return torch.where(nrm > 1e-5, q / nrm.clamp(min=1e-5), ident)


def _quat_rot_vec(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u = q[..., 1:4]
    w = q[..., 0:1]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def expand_guides_to_strands_torch(
    guides_local: torch.Tensor,
    binding: ScalpChildBinding,
    *,
    head_center: torch.Tensor | np.ndarray | None = None,
    rest_guides_local: torch.Tensor | None = None,
    n_pts: int = 24,
    lod_fraction: float = 1.0,
    base_root_radius_m: float = 0.000105,
    base_tip_radius_m: float = 0.000032,
    use_ribbon_clumping: bool = True,
    preserve_arc_length: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Expand `(N_g, K, 3)` guide strands on GPU into up to 100,000+ explicit 3D hair strands.

    Fully differentiable w.r.t. `guides_local` when called inside an autograd context, and
    zero-overhead under `torch.no_grad()` for real-time inference.

    When `rest_guides_local` is provided (dynamic motion!), transports each child's rest wave/offset
    via the parent guide's parallel-transported swing quaternion (`GuidePoseStation`), preventing
    lock flattening or cross-lock smearing during wind & head-whip animations!

    Supports Yuksel-style continuous LOD: setting `lod_fraction < 1.0` selects a deterministic
    prefix of `int(N * lod_fraction)` strands and scales strand radius by `1 / sqrt(lod_fraction)`
    to preserve total projected hair coverage identically across distances.

    Returns:
        `(strands_out [N_lod, n_pts, 3], eff_root_radius_m, eff_tip_radius_m)`
    """
    dev = guides_local.device
    dtype = guides_local.dtype
    lod_f = float(max(min(lod_fraction, 1.0), 1e-3))
    n_out = max(1, int(round(binding.n_strands * lod_f)))

    # Upsample sparse guides (e.g. K=16 -> P=24) smoothly via GPU Catmull-Rom BEFORE child gather!
    g_up = _upsample_guides_catmull_torch(guides_local, int(n_pts))  # (N_g, P, 3)
    g_root = g_up[:, 0:1, :]
    g_rel = g_up - g_root  # relative curves from each guide root

    # Parallel-transport swing quaternion for dynamic frames (AnyHair GuidePoseStation!)
    q_swing = None
    if rest_guides_local is not None:
        g_rest_up = _upsample_guides_catmull_torch(rest_guides_local.to(device=dev, dtype=dtype), int(n_pts))
        q_swing = _compute_guide_swing_quaternions_torch(g_rest_up, g_up)  # (N_g, P, 4)

    # Slice deterministic LOD prefix
    c_roots = binding.child_roots_local[:n_out].to(device=dev, dtype=dtype)
    g_idx = binding.guide_idx[:n_out].to(device=dev)
    g_w = binding.guide_weights[:n_out].to(device=dev, dtype=dtype)
    k_nbr = g_idx.shape[1]
    clump_s = binding.clump_strength[:n_out].to(device=dev, dtype=dtype)
    j_dir = binding.jitter_dir[:n_out].to(device=dev, dtype=dtype)
    j_amp = binding.jitter_amp[:n_out].to(device=dev, dtype=dtype)
    w_phase = binding.wave_phase[:n_out].to(device=dev, dtype=dtype)
    w_amp = binding.wave_amp[:n_out].to(device=dev, dtype=dtype)
    w_freq = binding.wave_freq[:n_out].to(device=dev, dtype=dtype)

    has_vol = (
        use_ribbon_clumping
        and binding.macro_lock_guide is not None
        and binding.loft_m is not None
        and binding.ribbon_angle is not None
    )
    ml_guide = binding.macro_lock_guide[:n_out].to(device=dev) if has_vol else None
    loft_m = binding.loft_m[:n_out].to(device=dev, dtype=dtype) if has_vol else None
    rib_ang = binding.ribbon_angle[:n_out].to(device=dev, dtype=dtype) if has_vol else None
    tip_feath = (
        binding.tip_feather_scale[:n_out].to(device=dev, dtype=dtype)
        if (has_vol and binding.tip_feather_scale is not None)
        else None
    )

    # Chunked GPU gather keeps peak VRAM ultra-low (< 140 MB even for 100k x 24 strands!)
    chunks: list[torch.Tensor] = []
    t_curve = torch.linspace(0.0, 1.0, int(n_pts), device=dev, dtype=dtype)  # (P,)
    s_env = torch.clamp((t_curve - 0.04) / 0.28, 0.0, 1.0)
    env_blend = (s_env * s_env * (3.0 - 2.0 * s_env)).view(1, -1, 1)

    # Monotonic tip-converging clump envelope (fixes broomstick tip flare!): smoothstep(0.05, 0.85, t)^1.2
    s_cl = torch.clamp((t_curve - 0.05) / 0.80, 0.0, 1.0)
    clump_env = torch.pow(s_cl * s_cl * (3.0 - 2.0 * s_cl), 1.2)
    loft_env = torch.pow(t_curve.clamp(min=1e-6), 1.35) * (1.0 - 0.25 * torch.pow(t_curve.clamp(min=1e-6), 3.0))
    wave_env = torch.pow(t_curve.clamp(min=1e-6), 1.15) * (1.0 - 0.35 * clump_env)

    chunk = 20_000
    for s0 in range(0, n_out, chunk):
        s1 = min(n_out, s0 + chunk)
        idx_c = g_idx[s0:s1]  # (C, K)
        w_c = g_w[s0:s1]      # (C, K)

        rel_avg = g_rel[idx_c[:, 0]] * w_c[:, 0:1, None]
        abs_avg = g_up[idx_c[:, 0]] * w_c[:, 0:1, None]
        for kk in range(1, k_nbr):
            rel_avg = rel_avg + g_rel[idx_c[:, kk]] * w_c[:, kk : kk + 1, None]
            abs_avg = abs_avg + g_up[idx_c[:, kk]] * w_c[:, kk : kk + 1, None]

        base_rel = c_roots[s0:s1, None, :] + rel_avg
        base_c = base_rel * (1.0 - env_blend) + abs_avg * env_blend

        # 2-level hierarchical lock clumping: pull strongly toward primary guide + gently toward macro-lock centerline!
        lock_sub = g_up[idx_c[:, 0]]
        if has_vol and ml_guide is not None:
            lock_macro = g_up[ml_guide[s0:s1]]
            lock_target = 0.68 * lock_sub + 0.32 * lock_macro
        else:
            lock_target = lock_sub
        alpha_c = torch.clamp(0.76 * clump_s[s0:s1, None] * clump_env[None, :], 0.0, 0.88).unsqueeze(-1)
        cur = base_c * (1.0 - alpha_c) + lock_target * alpha_c
        # Save target rest segment lengths before wave/ribbon displacement if inextensible re-projection requested
        seg_len_ref = (
            torch.linalg.norm(cur[:, 1:, :] - cur[:, :-1, :], dim=-1, keepdim=True).clamp(min=1e-5)
            if preserve_arc_length
            else None
        )

        # Compute local orthonormal ribbon frame `(tang, rad_out, across)` along each strand!
        t0_v = cur[:, 1:2, :] - cur[:, 0:1, :]
        tm_v = cur[:, 2:, :] - cur[:, :-2, :]
        t1_v = cur[:, -1:, :] - cur[:, -2:-1, :]
        tang = torch.cat([t0_v, tm_v, t1_v], dim=1)
        tang = tang / torch.linalg.norm(tang, dim=-1, keepdim=True).clamp(min=1e-6)

        # Outward radial direction from head center, orthogonalized against strand tangent
        rad_raw = cur / torch.linalg.norm(cur, dim=-1, keepdim=True).clamp(min=1e-5)
        rad_orth = rad_raw - (rad_raw * tang).sum(dim=-1, keepdim=True) * tang
        rad_nrm = torch.linalg.norm(rad_orth, dim=-1, keepdim=True)
        rad_out = torch.where(rad_nrm > 1e-4, rad_orth / rad_nrm.clamp(min=1e-4), j_dir[s0:s1, None, :])
        across = torch.linalg.cross(tang, rad_out, dim=-1)
        across = across / torch.linalg.norm(across, dim=-1, keepdim=True).clamp(min=1e-6)

        ang = t_curve[None, :] * (2.0 * math.pi * w_freq[s0:s1, None]) + w_phase[s0:s1, None]
        if has_vol and rib_ang is not None and loft_m is not None:
            # Elliptical ribbon cross-section (AnyHair 0.72 flattening) that tapers cleanly at tips!
            rib_taper = (0.35 + 0.65 * s_env.view(1, -1)) * (1.0 - 0.62 * clump_env.view(1, -1))
            cos_r = torch.cos(rib_ang[s0:s1]).view(-1, 1, 1)
            sin_r = torch.sin(rib_ang[s0:s1]).view(-1, 1, 1)
            rib_vec = across * cos_r + rad_out * (sin_r * 0.72)
            sep_offset = rib_vec * (j_amp[s0:s1, None] * rib_taper).unsqueeze(-1)
            # 4-layer volumetric loft along outward radial normal (Core=0mm -> Canopy/Halo=+5..8mm)
            loft_offset = rad_out * (loft_m[s0:s1, None] * loft_env[None, :]).unsqueeze(-1)
            # Phase-coherent macro-lock S-wave (primary lateral ripple along `across` + subtle 0.35x depth undulation!)
            w_m = (w_amp[s0:s1, None] * wave_env[None, :]).unsqueeze(-1)
            wave_offset = w_m * (across * torch.sin(ang).unsqueeze(-1) + 0.32 * rad_out * torch.cos(ang * 0.85).unsqueeze(-1))
            offset_rest = sep_offset + loft_offset + wave_offset
        else:
            tang_lat = torch.stack([-j_dir[s0:s1, 1], j_dir[s0:s1, 0], torch.zeros_like(j_dir[s0:s1, 0])], dim=-1)
            tang_lat = tang_lat / torch.linalg.norm(tang_lat, dim=-1, keepdim=True).clamp(min=1e-5)
            sep_mag = j_amp[s0:s1, None] * (0.55 * t_curve[None, :] + 0.45 * torch.sin(ang * 0.7) * t_curve[None, :]) * (1.0 - 0.58 * clump_env[None, :])
            wave_mag = w_amp[s0:s1, None] * wave_env[None, :] * torch.sin(ang)
            offset_rest = j_dir[s0:s1, None, :] * sep_mag.unsqueeze(-1) + tang_lat[:, None, :] * wave_mag.unsqueeze(-1)

        if q_swing is not None:
            q_p = q_swing[idx_c[:, 0]]
            offset_dyn = _quat_rot_vec(q_p, offset_rest)
        else:
            offset_dyn = offset_rest

        cur = cur + offset_dyn
        # Hard pin scalp root at exact d_head == 0.0 mm without breaking autograd!
        cur = torch.cat([c_roots[s0:s1, None, :], cur[:, 1:, :]], dim=1)

        # Optional natural edge tip feathering (evaluate spline along [0, tip_feather_scale] for V-tapered organic tips!)
        if tip_feath is not None:
            fs = tip_feath[s0:s1]  # (C,) in [0.88..1.00]
            # Vectorized piecewise-linear resample along curve index u_f = t_curve * fs * (P - 1)
            u_f = fs[:, None] * (t_curve[None, :] * float(int(n_pts) - 1))
            j0 = torch.clamp(torch.floor(u_f).long(), 0, int(n_pts) - 2)
            frac = (u_f - j0.to(dtype)).unsqueeze(-1)
            p_a = torch.gather(cur, 1, j0.unsqueeze(-1).expand(-1, -1, 3))
            p_b = torch.gather(cur, 1, (j0 + 1).unsqueeze(-1).expand(-1, -1, 3))
            cur = p_a * (1.0 - frac) + p_b * frac
            cur = torch.cat([c_roots[s0:s1, None, :], cur[:, 1:, :]], dim=1)

        # Optional inextensible segment-length re-projection so waves never stretch total hair length!
        if seg_len_ref is not None:
            scale_f = tip_feath[s0:s1].view(-1, 1, 1) if tip_feath is not None else 1.0
            d_cur = cur[:, 1:, :] - cur[:, :-1, :]
            d_hat = d_cur / torch.linalg.norm(d_cur, dim=-1, keepdim=True).clamp(min=1e-6)
            cur = torch.cat([c_roots[s0:s1, None, :], c_roots[s0:s1, None, :] + torch.cumsum(d_hat * (seg_len_ref * scale_f), dim=1)], dim=1)

        chunks.append(cur)

    strands = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    if head_center is not None:
        hc_t = (
            head_center.to(device=dev, dtype=dtype)
            if isinstance(head_center, torch.Tensor)
            else torch.as_tensor(head_center, device=dev, dtype=dtype)
        ).view(1, 1, 3)
        strands = strands + hc_t

    r_scale = 1.0 / math.sqrt(lod_f)
    return strands, float(base_root_radius_m * r_scale), float(base_tip_radius_m * r_scale)


def decode_safe_hair_follicle_strands_torch(
    roots: torch.Tensor,
    length_raw: torch.Tensor,
    alloc_logits: torch.Tensor,
    dir_raw: torch.Tensor,
    *,
    min_len_m: float = 0.015,
    max_len_m: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SAFE-Hair Eq. (7-8) forward-integrated persistent-follicle strand decoder (100% differentiable).

    Guarantees exact scalp root attachment (`strands[:, 0] == roots`, `0.000 mm` drift) by
    parameterizing every strand via `(total_length, normalized_segment_alloc, unit_directions)`:
        l_{r,t} = L_r * softmax(alloc_logits)_{r,t}
        x_{r,t+1} = x_{r,t} + l_{r,t} * d_hat_{r,t}

    Returns:
        `(strands [N, K, 3], unit_dirs [N, K-1, 3], total_len [N])`
    """
    total_len = (torch.nn.functional.softplus(length_raw) + float(min_len_m)).clamp(max=float(max_len_m))
    q_alloc = torch.softmax(alloc_logits, dim=-1)  # (N, K-1)
    seg_lens = total_len.unsqueeze(-1) * q_alloc   # (N, K-1)
    unit_dirs = dir_raw / torch.sqrt((dir_raw * dir_raw).sum(dim=-1, keepdim=True) + 1e-10)
    steps = seg_lens.unsqueeze(-1) * unit_dirs
    pts = torch.cat(
        [roots.unsqueeze(1), roots.unsqueeze(1) + torch.cumsum(steps, dim=1)],
        dim=1,
    )
    return pts, unit_dirs, total_len


def compute_safe_hair_validity_priors_torch(
    strands: torch.Tensor,
    unit_dirs: torch.Tensor,
    scalp_normals: torch.Tensor,
    *,
    vol_sdf_m: torch.Tensor | None = None,
    vol_tol_m: float = 0.0,
) -> dict[str, torch.Tensor]:
    """SAFE-Hair Sec. 3.5 geometric-validity priors: outward root attachment, bending smoothness, and 3D volume barrier."""
    # 1. Attachment prior: first segment emerges outward along scalp normal (prevents skull plunge!)
    ndot = (unit_dirs[:, 0, :] * scalp_normals).sum(dim=-1)
    loss_attach = torch.relu(0.15 - ndot).pow(2).mean()

    # 2. Bending smoothness prior: discourages abrupt kinks while allowing smooth curls/waves
    cos_bend = (unit_dirs[:, 1:, :] * unit_dirs[:, :-1, :]).sum(dim=-1)
    loss_bend = (1.0 - cos_bend).pow(2).mean()

    # 3. 3D volume / collision barrier (using differentiable Omega_hair SDF if provided)
    if vol_sdf_m is not None:
        # Ignore root node k=0 (exact scalp surface), penalize k=1..K-1 exiting Omega_hair!
        loss_vol = torch.relu(vol_sdf_m[:, 1:] - float(vol_tol_m)).pow(2).mean()
    else:
        loss_vol = strands.new_zeros(())

    return {
        "loss_attach": loss_attach,
        "loss_bend": loss_bend,
        "loss_vol": loss_vol,
    }


def project_strands_to_acceptance_volume_torch(
    strands_world: torch.Tensor,
    vol: Any,
    sdf_vol_zyx: torch.Tensor | None = None,
    *,
    max_out_m: float = 0.0015,
    n_iters: int = 3,
    step_scale: float = 0.85,
    preserve_arc_length: bool = True,
) -> torch.Tensor:
    """Smoothly pull expanded child strand vertices that poke outside `Omega_hair` back inside the hull.

    Leaves roots (`k == 0`) strictly pinned at `d_head == 0.0 mm` and leaves interior wave/loft
    structure untouched wherever `sdf <= max_out_m`. Eliminates post-loft crown poof and rear-side
    ballooning in 100K explicit Cycles strands while optionally preserving inextensible arc length.
    """
    pts = strands_world.clone()
    if pts.shape[1] <= 1:
        return pts
    sdf_t = sdf_vol_zyx if sdf_vol_zyx is not None else vol.to_torch_sdf(pts.device)
    seg_ref = (
        torch.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], dim=-1, keepdim=True).clamp(min=1e-5)
        if preserve_arc_length
        else None
    )
    roots = pts[:, 0:1, :].clone()

    # Chunk over strands to keep GPU peak VRAM minimal even for 100K+ strands
    chunk = 25_000
    n_s = pts.shape[0]
    for _ in range(max(1, int(n_iters))):
        out_chunks: list[torch.Tensor] = []
        for s0 in range(0, n_s, chunk):
            s1 = min(n_s, s0 + chunk)
            p_c = pts[s0:s1]
            p_mov = p_c[:, 1:, :]
            sdf_val = vol.signed_distance_torch(p_mov, sdf_t)
            excess = torch.relu(sdf_val - float(max_out_m))
            if torch.any(excess > 1e-5):
                grad = vol.sdf_grad_torch(p_mov, sdf_t)
                g_nrm = torch.linalg.norm(grad, dim=-1, keepdim=True).clamp(min=1e-4)
                g_hat = grad / g_nrm
                push = (float(step_scale) * excess).clamp(max=0.015).unsqueeze(-1)
                p_mov = p_mov - g_hat * push
            out_chunks.append(torch.cat([roots[s0:s1], p_mov], dim=1))
        pts = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)

        if seg_ref is not None:
            d = pts[:, 1:, :] - pts[:, :-1, :]
            d_hat = d / torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
            pts = torch.cat([roots, roots + torch.cumsum(d_hat * seg_ref, dim=1)], dim=1)

    return pts
