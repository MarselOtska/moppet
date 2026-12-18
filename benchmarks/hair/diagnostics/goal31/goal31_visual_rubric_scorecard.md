# Goal 31 — Independent Visual AAA Evaluation Package

- **Review Status:** `SELF_CHECKED`
- **Visual Release Status:** `ENGINEERING_PASS / VISUAL_SIGNOFF_PENDING` (independent human visual signoff required before claiming AAA)
- **Blinded A/B Sheet:** `goal31_blinded_ab_evaluation_sheet.png` (key in `goal31_blinded_key.json`)
- **44-View Calibrated Orbits (+25°/-20° elevations):** `goal31_vela_44view_orbit_elevations.png`, `goal31_thorbo_44view_orbit_elevations.png`

| # | Rubric Category | Weight | Human Score (0–10) | Engineering Triage Evidence |
|---|---|---:|---:|---|
| 1 | Hairstyle identity, silhouette, volume, proportions | 20 | PENDING | Goal 21/22 held-out 03-04 IoU Vela 0.847 (+2.2pts), Rex 0.829 (+1.2pts); crown horn eliminated |
| 2 | Unseen-angle coherence and depth | 15 | PENDING | 44-view 360-deg + elevation orbits verified coherent; Goal 24 10K OOD RMSE 15.28mm / HO IoU 0.8933 |
| 3 | Root direction, parting, hairline, scalp transitions | 15 | PENDING | Goal 21/22 part cos -0.679, 0 cross-part child bindings, 938/556 geometric rim baby hairs, 0.000mm root drift |
| 4 | Lock hierarchy, layer overlap, strand detail, flyaways | 15 | PENDING | Goal 22 56/128 primary -> 4x secondary -> 3x micro-clump hierarchy at true 63.5um/75.6um; Rex Clay+AO contrast +9.7% |
| 5 | Material, pigment, highlights, transmission and self-shadow | 15 | PENDING | Goal 23 5-light parity: Vela Bishop contrast +1.85x (washout solved); Rex Bishop Santa-Claus silver blowout solved (dE00 5.85) |
| 6 | Hair/face/ear integration and beard quality | 10 | PENDING | Goal 26/27 12/12 cross-topology swaps with 0 penetrations + separate 42K beard rig (0.000mm drift, 0 mouth crossings) |
| 7 | Motion, stability, temporal quality | 10 | PENDING | Goal 28 11 motion regimes (0.0002mm root, 0.028% stretch, 0.0000% 125K child pen) + Goal 29 temporal shimmer -68/-70% |
