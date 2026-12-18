"""Plan V4 A00 diagnostic: where the eyelid skin goes during blink and down-gaze (CB-07 / CB-08).

Draws the left eye region in a side view (Y forward-back, Z up) and a front view (X, Z):
- rest skin near the eye (grey), the globe/cornea outline (blue),
- the hidden socket cap (skin inside the globe at rest) at rest and posed, coloured by signed
  distance to the globe (red = in front of the cornea, i.e. visible),
- the rest aperture margin (upper and lower) at rest and posed.

    python tools/v4/a00_socket_cap_figure.py <asset> [--pose eyeBlinkLeft=1] [--pose eyeLookDownLeft=1]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import load_scene


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("--pose", action="append", default=["eyeBlinkLeft=1", "eyeLookDownLeft=1"])
    a = ap.parse_args()
    src = ROOT / "quality/aaa2027/golden-assets" / a.asset / "runtime/hero_lod0.glb"
    out = ROOT / "quality/aaa2027/v4/A00/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    sc = load_scene(src)
    W = sc.world_matrices()
    body = sc.skin_prim("body")
    cor = next(p for p in sc.prims if p.mesh_name.endswith("eye_cornea_left"))
    G = sc.posed(cor, {}, _world=W)
    v0 = sc.posed(body, {}, _world=W)
    m = gm.eye_aperture_margin(v0, body.faces, G, cor.faces)
    c = G.mean(0)
    near = np.linalg.norm(v0 - c, axis=1) < 0.03
    cap = m["inside_rest"]
    poses = [("rest", {})] + [(p, {p.split("=")[0]: float(p.split("=")[1])}) for p in a.pose]
    fig, axes = plt.subplots(2, len(poses), figsize=(5.2 * len(poses), 10), squeeze=False)
    for col, (label, w) in enumerate(poses):
        v = sc.posed(body, w, _world=W) if w else v0
        sd = gm.closed_mesh_signed_distance(v[cap], G, cor.faces) * 1000
        for row, (i, j, xl) in enumerate(((1, 2, "Y (mm, front is left)"), (0, 2, "X (mm)"))):
            ax = axes[row, col]
            ax.scatter((v[near, i] - c[i]) * 1000, (v[near, j] - c[j]) * 1000, s=0.4, c="0.75", lw=0)
            ax.scatter((G[:, i] - c[i]) * 1000, (G[:, j] - c[j]) * 1000, s=0.6, c="tab:blue", lw=0, alpha=0.4)
            sca = ax.scatter((v[cap, i] - c[i]) * 1000, (v[cap, j] - c[j]) * 1000, s=3, c=sd, cmap="coolwarm",
                             vmin=-6, vmax=6, lw=0)
            for k, col_ in (("upper", "darkgreen"), ("lower", "darkorange")):
                ax.plot((v[m[k], i] - c[i]) * 1000, (v[m[k], j] - c[j]) * 1000, ".", ms=2.5, c=col_, label=f"{k} margin")
            ax.set_aspect("equal")
            ax.set_xlim(-22, 22)
            ax.set_ylim(-20, 20)
            ax.set_xlabel(xl)
            ax.set_ylabel("Z (mm)")
            if row == 0:
                exposed = int((sd > 0).sum())
                gap = gm.lid_closure_gap(v, m)["max_mm"]
                ax.set_title(f"{label}\ncap verts in front of globe: {exposed}/{len(cap)}  (max {sd.max():.1f} mm)\n"
                             f"margin closure gap max {gap:.1f} mm", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(loc="lower left", fontsize=7, markerscale=3)
    fig.colorbar(sca, ax=axes, shrink=0.5, label="socket-cap signed distance to globe (mm, + = visible)")
    fig.suptitle(f"{a.asset} left eye: hidden socket cap vs lid margins (side view top, front view bottom)")
    path = out / f"{a.asset}_socket_cap.png"
    fig.savefig(path, dpi=110)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
