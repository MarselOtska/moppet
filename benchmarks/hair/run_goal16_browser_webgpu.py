"""Goal 16 — Real Browser Runtime & WebGPU Full-Character Hair Benchmark (1080p Headless Chrome).

Packs canonical Vela & Rex assets into:
  1. Full-character head mesh binary (interleaved pos/nrm/albedo + indices)
  2. Canonical-derived V-arc Hair Cards (`derive_canonical_hair_cards`)
  3. Native WebGPU 48-byte aligned Bishop-frame Hair Splat bundles (`Hero 64K`, `Gameplay 32K`, `Distant 12K`)

Then runs an in-process localhost HTTP server + real installed Chrome (`--headless=new --enable-unsafe-webgpu
--window-size=1920,1080`) in the SAME process (obeying Windows sandbox/server reachability), benchmarking:
  - Full-character 1080p FPS, P50/P95 frame time (`<= 16.7 ms` gate), and isolated hair-pass GPU delta (`<= 4.0 ms` gameplay LOD)
  - Visual matrix: Cards baseline vs WebGPU Gameplay 32K vs WebGPU Hero 64K vs Relit vs Wind Sway vs Distant Hybrid LOD
  - Moving orbit camera stability & VRAM footprint
  - Explicit WebGPU-disabled / `device.lost` graceful fallback to Cards (`forceFallback=true`)!
"""
from __future__ import annotations

import base64
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix
from moppet.hair.canonical_cards import derive_canonical_hair_cards, pack_webgpu_hair_splat_bundle
from moppet.hair.canonical_scalp import compute_vertex_normals

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)
REF_MOPPET = REPO_ROOT.parent / "moppet"
FROZEN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles" / "frozen_grooms"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal16_browser"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal16"


def _label(im: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 26), (16, 20, 26), -1)
    cv2.putText(t, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    return t


def _pack_character_browser_assets(cname: str, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    g_npz = np.load(FROZEN_DIR / f"{cname}_canonical_v4_125k.npz")
    step0_p = (
        REF_MOPPET / "out" / "hair_v2_vela" / "00_base" / "step0_report.json"
        if cname == "vela"
        else REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base" / "step0_report.json"
    )
    rep0 = json.loads(step0_p.read_text(encoding="utf-8"))
    hc = np.asarray(rep0["head_center"], dtype=np.float32)

    # 1. Pack full-character head mesh from aligned_face_npz
    fd = np.load(rep0.get("aligned_face_npz") or rep0["face_fitted_npz"])
    verts = (fd["verts"] if "verts" in fd else fd[fd.files[0]]).astype(np.float32)
    faces = (fd["faces"] if "faces" in fd else fd["tris"]).astype(np.uint32)
    nrms = compute_vertex_normals(verts.astype(np.float64), faces.astype(np.int32)).astype(np.float32)
    # Neutral calibrated skin albedo (alien lavender-blue for Vela, warm tanned human skin for Rex — inferred from bare studio image!)
    v_front = "03-01-front-head" if cname == "vela" else "03-01-head-front"
    bare = cv2.cvtColor(cv2.imread(str(rep0["cams"][v_front]["bare_png"])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sm = cv2.imread(str(Path(rep0["cams"][v_front]["masks_dir"]) / "skin.png"), 0)
    if sm is not None:
        sm_r = cv2.resize(sm, (bare.shape[1], bare.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        skin_srgb = np.median(bare[sm_r], axis=0) if np.any(sm_r) else np.array([0.65, 0.55, 0.50], dtype=np.float32)
    else:
        skin_srgb = np.array([0.65, 0.55, 0.50], dtype=np.float32)
    skin_lin = np.power(np.clip(skin_srgb, 0.02, 0.98), 2.2).astype(np.float32)
    head_vb = np.concatenate([verts, nrms, np.broadcast_to(skin_lin[None, :], verts.shape)], axis=1).astype("<f4")
    (out_dir / f"{cname}_head_vb.bin").write_bytes(np.ascontiguousarray(head_vb).tobytes())
    (out_dir / f"{cname}_head_ib.bin").write_bytes(np.ascontiguousarray(faces.reshape(-1), dtype="<u4").tobytes())

    # 2. Derive canonical curved V-arc Hair Cards from canonical guides!
    strands = g_npz["strands"].astype(np.float32)
    P_s = int(strands.shape[1])
    g_raw = g_npz["guides"].astype(np.float32)
    B_mat = build_clamped_cubic_bspline_matrix(g_raw.shape[1], P_s).detach().cpu().numpy().astype(np.float32)
    guides = np.einsum("pk,nkc->npc", B_mat, g_raw).astype(np.float32)
    guides[:, 0, :] = g_npz["guide_roots"].astype(np.float32)
    alb = g_npz["intrinsic_albedo_lin"].astype(np.float32)
    c_idx = g_npz["child_guide_idx"].astype(np.int64)
    # Per-guide average linear albedo from its child strands
    g_alb = np.full((len(guides), 3), np.median(alb, axis=(0, 1)), dtype=np.float32)
    for gi in range(len(guides)):
        m = c_idx[:, 0] == gi
        if np.any(m):
            g_alb[gi] = alb[m].mean(axis=(0, 1))
    g_lay = np.zeros(len(guides), dtype=np.int32)
    if "strand_layer" in g_npz:
        sl = g_npz["strand_layer"]
        for gi in range(len(guides)):
            m = c_idx[:, 0] == gi
            if np.any(m):
                g_lay[gi] = int(np.median(sl[m]))

    cards = derive_canonical_hair_cards(guides, guide_albedo_lin=g_alb, guide_layer=g_lay, head_center=hc, n_cards=420, base_width_m=0.017, seed=2026)
    card_vb = np.concatenate([
        cards["verts"], cards["normals"], cards["tangents"], cards["uvs"], cards["colors_lin"],
        cards["root_tip"][:, None], cards["strand_id"][:, None],
    ], axis=1).astype("<f4")  # 16 floats = 64 bytes/vert!
    (out_dir / f"{cname}_cards_vb.bin").write_bytes(np.ascontiguousarray(card_vb).tobytes())
    (out_dir / f"{cname}_cards_ib.bin").write_bytes(np.ascontiguousarray(cards["faces"].reshape(-1), dtype="<u4").tobytes())

    # 3. Pack WebGPU 48-byte Bishop-frame Splat bundles at Hero 64K, Gameplay 32K, and Distant 12K LODs!
    rad = g_npz["strand_radius_m"].astype(np.float32)
    lods = {}
    for lod_name, n_st, k_pts in (("hero", 64000, 10), ("gameplay", 32000, 9), ("distant", 12000, 7)):
        lods[lod_name] = pack_webgpu_hair_splat_bundle(
            out_dir / f"{cname}_splats_{lod_name}",
            strands, rad, alb, head_center=hc, max_strands=n_st, target_knots=k_pts,
        )

    return {
        "name": cname,
        "head_center": [float(x) for x in hc],
        "head_verts": int(len(verts)),
        "head_tris": int(len(faces)),
        "cards_stats": cards["stats"],
        "splat_lods": lods,
    }


def _write_benchmark_html(web_dir: Path, char_manifests: dict[str, Any]) -> None:
    # Copy moppet-hair-webgpu.js into serving dir so ES module import resolves cleanly
    (web_dir / "moppet-hair-webgpu.js").write_text(
        (REPO_ROOT / "web" / "moppet-hair-webgpu.js").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Moppet Goal 16 WebGPU 1080p Benchmark</title>
<style>body {{ margin:0; background:#222; overflow:hidden; }}</style>
</head><body>
<canvas id="cv" width="1920" height="1080"></canvas>
<script type="module">
import {{ MoppetHairWebGPURenderer }} from './moppet-hair-webgpu.js';

const CHARS = {json.dumps(char_manifests)};
const params = new URLSearchParams(location.search);
const forceFallback = params.get('fallback') === '1';

async function fetchF32(url) {{ return new Float32Array(await (await fetch(url)).arrayBuffer()); }}
async function fetchU32(url) {{ return new Uint32Array(await (await fetch(url)).arrayBuffer()); }}

async function postResult(endpoint, payload) {{
  await fetch(endpoint, {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload),
  }});
}}

async function measureMode(renderer, opts, nFrames = 45) {{
  const eye0 = [opts.hc[0], opts.hc[1] - opts.dist, opts.hc[2] + 0.02];
  // Warmup 6 frames
  for (let i = 0; i < 6; i++) {{
    renderer.renderFrame({{ ...opts, eye: eye0, target: opts.hc, timeSec: i * 0.016 }});
    if (renderer.device) await renderer.device.queue.onSubmittedWorkDone();
  }}
  const times = [];
  let lastInfo = {{}};
  for (let i = 0; i < nFrames; i++) {{
    const t0 = performance.now();
    const ang = opts.orbit ? (i / nFrames) * 0.65 - 0.325 : 0.0;
    const dx = opts.dist * Math.sin(ang);
    const dy = -opts.dist * Math.cos(ang);
    const eye = [opts.hc[0] + dx, opts.hc[1] + dy, opts.hc[2] + 0.02];
    lastInfo = renderer.renderFrame({{ ...opts, eye, target: opts.hc, timeSec: i * 0.016 }});
    if (renderer.device) await renderer.device.queue.onSubmittedWorkDone();
    times.push(performance.now() - t0);
  }}
  times.sort((a, b) => a - b);
  const p50 = times[Math.floor(times.length * 0.50)];
  const p95 = times[Math.floor(times.length * 0.95)];
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  return {{
    p50_ms: +p50.toFixed(3),
    p95_ms: +p95.toFixed(3),
    mean_ms: +mean.toFixed(3),
    fps_mean: +(1000.0 / Math.max(mean, 0.01)).toFixed(1),
    activeMode: lastInfo.activeMode,
    hairPrimitives: lastInfo.hairPrimitives,
  }};
}}

async function run() {{
  const canvas = document.getElementById('cv');
  const renderer = new MoppetHairWebGPURenderer(canvas);
  const initInfo = await renderer.init({{ forceFallback }});
  const report = {{ initInfo, resolution: [canvas.width, canvas.height], forceFallback, characters: {{}} }};

  for (const cname of ['vela', 'thorbo']) {{
    const cm = CHARS[cname];
    const hc = cm.head_center;
    const headVB = await fetchF32(`./${{cname}}_head_vb.bin`);
    const headIB = await fetchU32(`./${{cname}}_head_ib.bin`);
    const cardVB = await fetchF32(`./${{cname}}_cards_vb.bin`);
    const cardIB = await fetchU32(`./${{cname}}_cards_ib.bin`);
    renderer.uploadHeadMesh(headVB, headIB);
    renderer.uploadHairCards(cardVB, cardIB);

    const lodUploaded = {{}};
    for (const lod of ['hero', 'gameplay', 'distant']) {{
      const buf = await fetchF32(`./${{cname}}_splats_${{lod}}.bin`);
      lodUploaded[lod] = renderer.uploadHairSplats(lod, buf, cm.splat_lods[lod].n_splats);
    }}

    // Measure head-only baseline to isolate hair GPU contribution accurately!
    const headOnly = await measureMode(renderer, {{ hc, dist: 0.92, mode: '__head_only__', orbit: false }}, 25);
    const cardsBench = await measureMode(renderer, {{ hc, dist: 0.92, mode: 'cards', orbit: false }}, 35);
    const gameBench = await measureMode(renderer, {{ hc, dist: 0.92, mode: 'gameplay', orbit: true, windAmp: 0.5 }}, 45);
    const heroBench = await measureMode(renderer, {{ hc, dist: 0.56, mode: 'hero', orbit: false }}, 35);
    const distBench = await measureMode(renderer, {{ hc, dist: 2.10, mode: 'hybrid_lod', orbit: false }}, 25);

    // Capture 4 representative screenshots (Cards, Gameplay 32K, Hero 64K Relit, Distant Hybrid LOD)
    const shots = [
      ['cards', {{ hc, dist: 0.85, mode: 'cards', windAmp: 0.0 }}],
      ['gameplay_32k', {{ hc, dist: 0.85, mode: 'gameplay', windAmp: 0.0 }}],
      ['hero_64k_relit', {{ hc, dist: 0.62, mode: 'hero', keyDir: [-0.75, -0.45, 0.48], keyCol: [1.1, 0.92, 0.78], fillDir: [0.65, 0.55, 0.52], fillCol: [0.45, 0.65, 1.0], windAmp: 0.65 }}],
      ['hybrid_distant', {{ hc, dist: 1.85, mode: 'hybrid_lod', windAmp: 0.0 }}],
    ];
    for (const [stag, sopts] of shots) {{
      const eye = [hc[0], hc[1] - sopts.dist, hc[2] + 0.02];
      renderer.renderFrame({{ ...sopts, eye, target: hc, timeSec: 0.75 }});
      if (renderer.device) await renderer.device.queue.onSubmittedWorkDone();
      const pngDataUrl = canvas.toDataURL('image/png');
      await postResult(`/shot?name=${{cname}}_${{forceFallback ? 'fallback_' : ''}}${{stag}}.png`, {{ dataUrl: pngDataUrl }});
    }}

    report.characters[cname] = {{
      lodUploaded,
      vram_mb: +(renderer.vramBytes / (1024 * 1024)).toFixed(2),
      head_only_p50_ms: headOnly.p50_ms,
      cards_1080p: cardsBench,
      gameplay_32k_1080p: {{
        ...gameBench,
        hair_gpu_delta_p50_ms: +Math.max(0.0, gameBench.p50_ms - headOnly.p50_ms).toFixed(3),
      }},
      hero_64k_1080p: {{
        ...heroBench,
        hair_gpu_delta_p50_ms: +Math.max(0.0, heroBench.p50_ms - headOnly.p50_ms).toFixed(3),
      }},
      hybrid_distant_1080p: distBench,
    }};
  }}
  await postResult('/report', report);
  document.title = 'BENCH_DONE';
}}

run().catch(async (err) => {{
  await postResult('/report', {{ error: String(err), stack: err?.stack || '' }});
  document.title = 'BENCH_ERROR';
}});
</script></body></html>
"""
    (web_dir / "bench.html").write_text(html, encoding="utf-8")


def _run_chrome_session(chrome_exe: Path, web_dir: Path, shot_dir: Path, *, force_fallback: bool) -> dict[str, Any]:
    """Start localhost HTTP server + launch headless Chrome in the SAME process (Windows Rule 8 compliant!)."""
    result_box: dict[str, Any] = {}
    done_ev = threading.Event()
    shot_dir.mkdir(parents=True, exist_ok=True)

    class _Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".js": "application/javascript",
            ".mjs": "application/javascript",
            ".bin": "application/octet-stream",
            ".json": "application/json",
            ".html": "text/html",
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def log_message(self, format, *args):
            print(f"    [HTTP] {format % args}", flush=True)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            if self.path.startswith("/shot?name="):
                fname = self.path.split("name=", 1)[1]
                raw_b64 = body["dataUrl"].split(",", 1)[1]
                (shot_dir / fname).write_bytes(base64.b64decode(raw_b64))
            elif self.path == "/report":
                result_box.update(body)
                done_ev.set()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = _ThreadedServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    prof_dir = shot_dir.parent / ("chrome_prof_fb" if force_fallback else "chrome_prof_gpu")
    prof_dir.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}/bench.html" + ("?fallback=1" if force_fallback else "")
    cmd = [
        str(chrome_exe),
        "--headless=new",
        f"--user-data-dir={prof_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--window-size=1920,1080",
        "--remote-debugging-port=0",
        url,
    ]
    if force_fallback:
        cmd.insert(2, "--disable-webgpu")
    else:
        cmd.insert(2, "--enable-unsafe-webgpu")
        cmd.insert(3, "--use-angle=d3d11")
        cmd.insert(4, "--ignore-gpu-blocklist")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ok = done_ev.wait(timeout=60.0)
    time.sleep(0.4)
    try:
        proc.terminate()
        out_s, err_s = proc.communicate(timeout=5.0)
    except Exception:
        proc.kill()
        out_s, err_s = proc.communicate()
    if not ok:
        result_box["timeout_stderr"] = err_s[-1200:]
    httpd.shutdown()
    httpd.server_close()
    return result_box


def main() -> None:
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    web_dir = RUN_DIR / "serve"
    shot_dir = RUN_DIR / "shots"
    print("=== Goal 16: Real Browser Runtime & WebGPU Full-Character 1080p Benchmark ===", flush=True)

    chrome_exe = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome_exe is None:
        raise FileNotFoundError("Neither Chrome nor Edge found for real browser WebGPU benchmark!")

    char_manifests = {}
    for cname in ("vela", "thorbo"):
        char_manifests[cname] = _pack_character_browser_assets(cname, web_dir)
        print(f"  [Packed {cname}] head_tris={char_manifests[cname]['head_tris']} | cards_tris={char_manifests[cname]['cards_stats']['n_tris']} | gameplay_splats={char_manifests[cname]['splat_lods']['gameplay']['n_splats']} ({char_manifests[cname]['splat_lods']['gameplay']['size_mb']}MB)", flush=True)

    _write_benchmark_html(web_dir, char_manifests)

    print(f"  [Browser 1/2: Native WebGPU 1080p] Launching {chrome_exe.name}...", flush=True)
    webgpu_res = _run_chrome_session(chrome_exe, web_dir, shot_dir, force_fallback=False)
    print(f"  [WebGPU Result] backend={webgpu_res.get('initInfo', {}).get('backend')}", flush=True)

    print(f"  [Browser 2/2: Graceful Card Fallback] Launching {chrome_exe.name} (--disable-webgpu)...", flush=True)
    fallback_res = _run_chrome_session(chrome_exe, web_dir, shot_dir, force_fallback=True)
    print(f"  [Fallback Result] backend={fallback_res.get('initInfo', {}).get('backend')}", flush=True)

    # Compose visual matrix (Cards Baseline | WebGPU Gameplay 32K | WebGPU Hero 64K Relit+Wind | Hybrid Distant | Fallback)
    rows = []
    tw, th_px = 480, 270
    for cname in ("vela", "thorbo"):
        tiles = []
        cd = webgpu_res.get("characters", {}).get(cname, {})
        for stag, title in (
            (f"{cname}_cards.png", f"{cname} Cards ({cd.get('cards_1080p', {}).get('fps_mean', 0):.0f} FPS)"),
            (f"{cname}_gameplay_32k.png", f"WebGPU 32K ({cd.get('gameplay_32k_1080p', {}).get('fps_mean', 0):.0f} FPS, P95={cd.get('gameplay_32k_1080p', {}).get('p95_ms', 0):.1f}ms)"),
            (f"{cname}_hero_64k_relit.png", f"WebGPU 64K Relit+Wind ({cd.get('hero_64k_1080p', {}).get('fps_mean', 0):.0f} FPS)"),
            (f"{cname}_hybrid_distant.png", f"Hybrid Distant ({cd.get('hybrid_distant_1080p', {}).get('activeMode', '?')})"),
            (f"{cname}_fallback_cards.png", "No-WebGPU Fallback"),
        ):
            p = shot_dir / stag
            if p.exists():
                im = cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), (tw, th_px), interpolation=cv2.INTER_AREA)
            else:
                im = np.full((th_px, tw, 3), 40, dtype=np.uint8)
            tiles.append(_label(im, title))
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).save(DIAG_DIR / "goal16_browser_webgpu_matrix.png")

    w_chars = webgpu_res.get("characters", {})
    gate_checks = {
        "webgpu_native_verified": webgpu_res.get("initInfo", {}).get("backend") == "webgpu",
        "fallback_verified": fallback_res.get("initInfo", {}).get("backend") == "canvas2d_cards_fallback",
        "gameplay_1080p_60fps_p95_le_16_7ms": bool(w_chars) and all(
            w_chars[c]["gameplay_32k_1080p"]["p95_ms"] <= 16.7 for c in ("vela", "thorbo") if c in w_chars
        ),
        "gameplay_hair_gpu_le_4ms": bool(w_chars) and all(
            w_chars[c]["gameplay_32k_1080p"]["hair_gpu_delta_p50_ms"] <= 4.0 for c in ("vela", "thorbo") if c in w_chars
        ),
        "hybrid_lod_switches_cleanly": bool(w_chars) and all(
            w_chars[c]["hybrid_distant_1080p"]["activeMode"] == "cards" for c in ("vela", "thorbo") if c in w_chars
        ),
    }
    summary = {
        "goal": "16",
        "gate_pass": all(gate_checks.values()),
        "gate_checks": gate_checks,
        "browser_exe": str(chrome_exe),
        "asset_manifests": char_manifests,
        "webgpu_1080p": webgpu_res,
        "fallback_1080p": fallback_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal16_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Goal 16] COMPLETE ({'PASS' if summary['gate_pass'] else 'FAIL'}) checks={gate_checks} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
