# Moppet Hair Engine v4 — Runtime & Platform Support Matrix

- **Frozen Release Candidate Commit:** `45154c0203c499fdf85e5062b29031433288a690` (`8a96d06` production code, branch `agy-crybaby`)
- **Release Classification:** `LIMITED_ENGINEERING_RELEASE / SEALED_CERTIFICATION_PARTIAL (6/7) / VISUAL_SIGNOFF_PENDING`
- **Declared Reference Hardware:** Windows 11, NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, Driver `621.47`, CUDA `12.8`/`13.4`), Python `3.12`

---

## 1. Verified Engine & Runtime Targets

| Target Runtime | Verified Version | Asset Input | Verification Status | Measured Performance (RTX 4090) | Documented Limits & Fallbacks |
|---|---|---|---|---|---|
| **Offline Path Tracing (Track 1)** | Blender `5.3.0` (Cycles OptiX) | Canonical `.npz` / `.cbhair` v2 -> 125K thick curves + 56K beard curves (`pass_index` 5=scalp, 6=beard, 7=root cap) | **VERIFIED** (`/goal 10`, `/goal 11`) | `~18–25s` per 1024px 64spp OIDN frame + 32-bit float EXR | Physics-driven BSDF selection: `CHIANG ABSORPTION` for `mel < 0.30` (blonde multiple scattering); `HUANG ABSORPTION aspect=0.85` for `mel >= 0.30` (dark fiber separation). Zero light-linking cheats in parity tests. |
| **PyTorch CUDA 3DGS (Track 2 & Track 3)** | PyTorch CUDA + custom `gaussian_hair_cuda.cu` | Canonical `.cbhair` v2 / 125K strands (Cylindrical or Bishop-frame Gaussians) | **VERIFIED** (`/goal 12`, `/goal 17`) | Single Hero 64K (512px): `19.8 ms` P50 (`50.6 FPS`, `1.1 GB` VRAM); Crowd 4 chars: `22.9 ms` (`43.7 FPS`); Crowd 8 chars: `32.0 ms` (`31.2 FPS`, `569 MB` VRAM); Crowd 16 chars: `50.4 ms` (`19.9 FPS`, `569 MB` VRAM) | Uses EWA dilation opacity compensation `sqrt(det_raw/det_reg)`, `-0.5px` Cycles pixel-center alignment, pole-free Bishop transport, and Kubelka-Munk / dual-scattering series. Separate `quality_mode=True` vs Fast LOD. |
| **Unreal Engine Groom** | Unreal Engine **`5.9.0-61469031+++UE5+Release-5.9`** | Pure-Python Ogawa Alembic `.abc` (`export_ue_groom_alembic`, `width_is_diameter=False`, Blender RH -> UE5 LH cm `(-y,-x,z)*100`) | **VERIFIED LIVE** (`/goal 15`) | Live import/bind/render: `46.8s`; Windows ZenStore Cook: `22.1s`, `0` errors, `0` warnings, `645` packages (`217.1 MB` Groom, `3.32 MB` GroomBinding) | Required plugins: `HairStrands`, `AlembicHairImporter`, `Niagara`, `PythonScriptPlugin`, `EditorScriptingUtilities`. Verified 125K Vela + 181K multi-group Rex (`Group_0` scalp 125K + `Group_1` beard 56K), `0` missing roots, `0.00 cm` bounds offset, 3 LODs. Untested on UE `< 5.9` or consoles. |
| **Browser WebGPU + Cards Fallback** | Chrome `1920x1080` Native WebGPU (D3D11, `maxStorage=128MB`) + `web/moppet-hair-webgpu.js` + `web/moppet-materials-webgpu.js` | 48-byte aligned FP32 `.bin` splat bundles + canonical V-arc cards `.npz`/geometry | **VERIFIED LIVE** (`/goal 16`, `/goal 17`) | Full character (`107K`-tri head) @ `1080p`: Gameplay 32K (`256K` splats, `11.7 MB` / `10.1 MB` gzip): **`286–335 FPS` (`P95 = 4.4–5.0 ms`)**; Hero 64K (`576K` splats, `26.4 MB`, `53.2 MB` VRAM): **`307–311 FPS` (`P95 = 4.5–4.9 ms`)**; Cards (`13.4K` tris): **`299–312 FPS`**; `--disable-webgpu` fallback: `35–38 FPS` | Enforces `maxStorageBufferBindingSize` guard (`128 MB`), `device.lost` recovery, automatic distant Hybrid LOD switch to cards, and Canvas2D/card fallback when WebGPU is unavailable. Budgets verified ONLY on declared RTX 4090 desktop Chrome; mobile/iGPU budgets are NOT certified. |

---

## 2. Canonical Packaging & Multi-LOD Specification (`schema_version: 1.0.0`)

Packaged via `src/moppet/hair/packaging.py::package_production_hair_asset` (bit-exact deterministic SHA-256 via `gzip mtime=0`):

| Tier | Representation | Strands / Primitives | Raw Size | Gzip Transfer | Target Screen Height (12% Hysteresis) | Verified Silhouette IoU vs 125K | Verified Mean Hue ΔE00 vs 125K |
|---|---|---|---:|---:|---|---:|---:|
| **Canonical** | `.cbhair` v2 FP32 guides (`2,048` × `8` ctrl) | 2,048 guides -> 125K strands | `215 KB` | `215 KB` | Offline source of truth | `1.000` | `0.00` |
| **UE 5.9** | Ogawa Alembic `.abc` | 125K scalp (+56K beard) | `84–137 MB` | N/A | UE 5.9 Editor / Cook | `1.000` | N/A |
| **LOD0 Hero** | WebGPU Bishop splats (`.bin`) | 64K strands (`576K` splats) | `26.4 MB` | `22.6 MB` | `>= 420 px` | `0.961–0.980` | `0.24–1.29` |
| **LOD1 Gameplay** | WebGPU Bishop splats (`.bin`) | 32K strands (`256K` splats) | `11.7 MB` | `10.1 MB` | `200–420 px` | `0.935–0.953` | `0.45–1.31` |
| **LOD2 Medium** | WebGPU Bishop splats (`.bin`) | 12K strands (`72K` splats) | `3.3 MB` | `2.85 MB` | `95–200 px` | `0.866–0.883` | `1.09–1.73` |
| **LOD3 Distant** | Canonical V-arc curved cards | 360 cards (`11.5K` tris) | `0.27 MB` | `0.27 MB` | `< 95 px` | Distant shell | N/A |

- **LOD Anti-Aliasing & Short-Buzz Floor (`ISSUE-G18-03` CLOSED):** `resample_polylines_uniform` + `compute_adaptive_lod_retention` (`enforce_buzz_floor=True` in `packaging.py`, retaining `>= 88%` strands + `(N0/Nk)^0.48` OD on `< 3.5 cm` buzz cuts or `< 12K` sparse guides; verified **`0.9801` mean / `0.9490` worst buzz LOD IoU** on `sealed_v2`) + linear sibling-clump albedo prefiltering (`prefilter_lod_albedo`, `w = 1 - sqrt(Nk/N0)`).

---

## 3. Dynamics & Motion Operating Envelope (`/goal 14`)

- **Deterministic ADMM Cosserat Teacher (`admm_cosserat_rod.py`):** Recalibrated to physical fiber radius (`45.3 µm`), 7-capsule head/jaw/ear/neck/shoulder collision proxies, `0.0000 mm` guide root drift, `<= 0.0003%` P95 stretch across 13 regimes & 30/60/120 Hz (`17–18.5 ms/f`).
- **125K Child Deformation (`hybrid_coupling.py::expand_cbhair_guides_to_strands_torch`):** True Bishop-frame rotation `dq = q_cur * conj(q_rest)` + 3-pass alternating GPU capsule clearance + arc-length polish (`0.000–0.006%` child collision penetration vs `4.0–13.5%` legacy; `0.00028 mm` root drift).
- **Neural Student (`HairMotionNetV2`, `139 KB` FP16, `0.29–0.58 ms/f`):** Verified `1.94%` median normalized tip error on draped hair (Vela) and `6.24%` (`2.68 mm`) on ultra-short `3–6 cm` stiff crops (Thorbo). **Safety Rule:** `rollout_hair_motion_net_v2_safe` automatically falls back to deterministic ADMM teacher on out-of-distribution kinematics (`OODEnvelopeConfig`) or FPS mismatch (`0.000 mm` error); route `< 7 cm` stiff crops to deterministic ADMM teacher when `<= 5%` relative tip error is mandatory.
