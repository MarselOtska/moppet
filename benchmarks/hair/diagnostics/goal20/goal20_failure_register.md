# Goal 20 (P0) — Visual Failure Isolation & Diagnostic Register

- **Branch / Commit:** `agy-crybaby` (`8682ea09`; separate read-only `claude-moppet`: `d2bc76f6`)
- **Source Tree SHA-256:** `7e80c79022e393b8804aaef7c46f11c243da206d3bf39ae1ea033f30f1a80caa`

## 1. Vela White-Hair Washout Quantitative Ablation (Fixed Frozen Groom, Matched Lighting)

| Mode | Studio HDR >1.0 (%) | Studio HDR P90 | Studio Contrast | Studio ΔE00 vs Cycles | Dir-Key HDR >1.0 (%) | Dir-Key Contrast | Dir-Key ΔE00 vs Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Bishop (v4) | `0.0%` | `0.464` | `0.0087` | `7.77` | `0.0%` | `0.0094` | `11.77` |
| 2. Fix MS Series Runaway | `0.0%` | `0.129` | `0.0066` | `29.03` | `0.0%` | `0.0088` | `20.01` |
| 3. Calibrated 55 µm Diam | `0.0%` | `0.462` | `0.0089` | `7.89` | `0.0%` | `0.0095` | `11.73` |
| 4. 112³ Crevice Self-Shadow | `0.0%` | `0.455` | `0.0114` | `8.42` | `0.0%` | `0.0121` | `11.20` |
| 5. Physical Combined (2+3+4) | `0.0%` | `0.117` | `0.0095` | `31.85` | `0.0%` | `0.0114` | `21.17` |
| 6. Cycles 32-Bounce Reference | `—` | `—` | `0.0371` | `0.00` | `—` | `0.0280` | `0.00` |

## 2. Ranked Root-Cause Failure Register

- **`FAIL-G20-01` (P0_CRITICAL, Target: Goal 23):** *Vela solid off-white mass / 4.3x lower local lock contrast in Bishop 3DGS vs Cycles on identical curves* — Diagnostic HDR telemetry disproved >1.0 clipping (0.0% >1.0, P90=0.4644) and proved THREE compounding causes: (1) Vela's inferred intrinsic pigment is nearly flat uniform beige across all 125K strands (zero lock-to-lock tonal contrast & root warmth), (2) Bishop's isotropic ambient + Kubelka-Munk multi-scatter term dominates ~85% of blonde radiance with a blurry 56^3 voxel grid that erases inter-lock crevices (local RMS contrast = 0.0087 vs Cycles 0.0371, a 4.3x loss!), and (3) eps_2d Gaussian blending averages 15-30 identically lit strands into a solid sheet (coverage=0.9643). Raising shadow resolution to 112^3 + sigma_ext=9.5 alone lifted Bishop contrast +31% (0.0087 -> 0.0114) without darkening blonde; Goal 23 must combine micro-crevice self-shadowing, per-lock/root melanin variation, and azimuthal fiber shading.
- **`FAIL-G20-02` (P0_CRITICAL, Target: Goal 21 & 22):** *Vela peaked 10-o'clock crown corner, helmet-like forehead hairline, bulky uniform side curtains, disorganized rear-side locks* — Isolated cleanly via Cycles Guide-Only (2,048), Clay+AO, and 9-angle 1K crops vs Clean-Room QC Artist Bob: reconstructed 2,048 guides exhibit an upper-left crown peak/dog-ear, a residual upper-right rear hull corner on Back 180, sharp dense root placement right up to the forehead mask edge (Cap-Only proved the recessed root cap is NOT the cause!), cross-part guide bridging, and non-staggered uniform side-curtain masses.
- **`FAIL-G20-03` (P0_HIGH, Target: Goal 22 & 23):** *Cycles platinum fiber over-thickening & Rex Bishop over-bright silver streak mismatch* — Effective Cycles fiber diameter on Vela is 132.48 um (`rad_mult=1.44` vs true fine blonde 55-70 um) and Rex is 136.16 um. In Bishop 3DGS, Rex's 10.3% discrete silver fibers (0.65 linear vs 0.02 brown) over-brighten into ~50% frosted streaks compared to Cycles HUANG's tasteful subtle silver highlights — requiring calibrated multi-scatter/specular parity for mixed melanin.
- **`FAIL-G20-04` (P0_HIGH, Target: Goal 21 & 22):** *Rex uniform bushy spike distribution & thin rear-left occiput patch (v_m135)* — 1K 9-angle Cycles renders expose a thin root patch on Rex's occluded rear-left occiput (`v_m135`) and overly uniform bushy clusters across the crown rather than varied-length directional multi-scale hero spikes with tapered tips.
- **`FAIL-G20-05` (P1_MEDIUM, Target: Goal 28):** *Wind isolated long flyaway loops & bulk interior lock sway* — Reproduced wind timestamps (t=0.0s, 0.83s, 1.88s) show isolated layer-3 halo loops separating far off the silhouette while dense interior locks translate together because ADMM Cosserat lacks guide-to-guide contact/friction and length/diameter drag shielding.
