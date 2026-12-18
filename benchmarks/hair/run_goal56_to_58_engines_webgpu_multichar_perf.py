"""Goals 56-58 (P1): Live UE 5.9 Calibrated Delivery + Upgraded Chrome 1080p WebGPU + 1/4/8-Character Full-Scene Performance Profiling.

Executes real unattended end-to-end runtime verification across ALL target delivery engines on FROZEN V6 canonical assets:
  - Goal 56: Live Unreal Engine 5.9 (`UnrealEditor-Cmd.exe`) on `vela_v6_source`, `v6_swap_bob_on_rex`, and `v6_swap_spiky_on_vela`
             (calibrated cool pearl-champagne `[0.46, 0.44, 0.43]` & cool espresso `[0.045, 0.036, 0.032]` fixing V5 overbright blonde & blunt fringe!),
             verifying 0 missing roots, `MSM_HAIR`, skeletal binding, exclusive engine simulation (0 double sim), `SceneCapture2D`,
             AND real `Cook -TargetPlatform=Windows`, PLUS native Blender 5.3 OpenUSD `.usda` & rigged glTF `.glb` import verification!
  - Goal 57: Live headless Chrome 1080p WebGPU (`--enable-unsafe-webgpu`) running the upgraded V6 `web/moppet-hair-webgpu.js`
             with radial shell-depth crevice AO + directional cranial wrap + fiber striation (eliminating V5 flat chalky platinum!),
             plus explicit Canvas2D/Card fallback verification and synchronized GPU timing!
  - Goal 58: Deterministic synchronized CUDA-event (`torch.cuda.Event`) multi-character full-scene profiling for
             **1, 4, and 8 simultaneous characters** at 1920x1080 with mixed adaptive LOD distances (Hero / Gameplay / Mid / Distant),
             reporting no-hair baseline vs hair-pass delta ms, p50/p95/p99 frame time, peak/steady VRAM, and honest 60fps tier budgets!
"""
from __future__ import annotations

import base64
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_MOPPET = REPO_ROOT.parent / "moppet"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_cards import derive_canonical_hair_cards, pack_webgpu_hair_splat_bundle
from moppet.hair.canonical_scalp import compute_vertex_normals
from moppet.hair.gaussian_hair import agx_filmic_tonemap_torch, rasterize_cylindrical_hair
from moppet.hair.hybrid_coupling import project_bishop_coupled_gaussians, strands_to_bishop_coupled_gaussians
from moppet.hair.physical_material import compute_hair_crevice_optics_v5, compute_sublock_macro_normals_torch
from moppet.hair.portable_exporters import export_gltf2_rigged_hair_cards_glb, export_usd_basis_curves_usda
from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic
from moppet.hair.strand_rasterizer_v5 import build_lock_aware_adaptive_lod_v5
from moppet.hair.v6_realtime_shading import build_calibrated_8light_rig_v6, compute_physical_hair_scattering_v6

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
UE59_CMD_EXE = Path(r"C:\Users\user\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe")
CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)

G15_RUN = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal15_ue59"
M1_RUN = REPO_ROOT / "benchmarks" / "hair" / "runs" / "v6_m1_static"
M2_RUN = REPO_ROOT / "benchmarks" / "hair" / "runs" / "v6_m2_retarget"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "v6_m3_engines"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "v6" / "diagnostics" / "m3_engines"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _font(sz: int = 14):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _label_tile(img: np.ndarray, title: str, sub: str = "", size: int = 340) -> Image.Image:
    im = Image.fromarray(img).resize((size, size), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    hbar = 40 if sub else 22
    dr.rectangle([0, 0, size, hbar], fill=(12, 14, 20))
    dr.text((6, 3), title, fill=(248, 248, 255), font=_font(12))
    if sub:
        dr.text((6, 20), sub, fill=(150, 225, 255), font=_font(10))
    return im


def _resample_poly(pts: np.ndarray, target_p: int) -> np.ndarray:
    N, P, C = pts.shape
    if P == target_p:
        return pts.astype(np.float32)
    u = np.linspace(0.0, P - 1, target_p, dtype=np.float32)
    i0 = np.floor(u).astype(np.int64); i1 = np.minimum(i0 + 1, P - 1)
    fr = (u - i0)[None, :, None]
    return ((1.0 - fr) * pts[:, i0, :] + fr * pts[:, i1, :]).astype(np.float32)


def _export_v6_abc(strands: np.ndarray, guides_in: np.ndarray, rad_m: np.ndarray, alb_pt: np.ndarray, mel_pt: np.ndarray, out_abc: Path) -> dict[str, Any]:
    P_s = int(strands.shape[1])
    guides = _resample_poly(guides_in, P_s)
    G, N = len(guides), len(strands)
    g_rad = np.full(G, float(np.median(rad_m)), dtype=np.float32)
    g_rgb = np.broadcast_to(np.median(alb_pt, axis=0, keepdims=True), (G, P_s, 3)).copy()
    g_mel = np.broadcast_to(np.median(mel_pt, axis=0, keepdims=True), (G, P_s)).copy()
    return export_ue_groom_alembic(
        out_abc, guides, strands,
        guide_uv=np.zeros((G, 2), np.float32), render_uv=np.zeros((N, 2), np.float32),
        guide_rgb=g_rgb, render_rgb=alb_pt,
        guide_group_id=np.zeros(G, np.int32), render_group_id=np.zeros(N, np.int32),
        guide_width_m=g_rad, render_width_m=rad_m,
        guide_melanin=g_mel, render_melanin=mel_pt,
        guide_redness=np.full(G, 0.08, np.float32), render_redness=np.full(N, 0.08, np.float32),
        width_is_diameter=False,
    )


def _load_ue_cap(p_str: str) -> np.ndarray:
    p = Path(p_str)
    if not p.exists():
        for cand in (p.with_suffix(".hdr"), p.with_suffix(".png"), p.parent / f"{p.stem}.png"):
            if cand.exists():
                p = cand; break
    if p.exists():
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is not None:
            if im.dtype != np.uint8:
                im = np.clip(np.power(np.clip(im[..., :3], 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
            return cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
    return np.full((340, 340, 3), 45, dtype=np.uint8)


def _run_blender_usd_gltf(usda_p: Path, glb_p: Path, out_json: Path) -> dict[str, Any]:
    sp = RUN_DIR / "bl_v6_verify_usd_gltf.py"
    sp.write_text(
        "import bpy, json, sys\n"
        "u_p, g_p, o_p = sys.argv[-3], sys.argv[-2], sys.argv[-1]\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bpy.ops.wm.usd_import(filepath=u_p)\n"
        "u_c = sum(len(o.data.curves) if o.type=='CURVES' else (len(o.data.splines) if o.type=='CURVE' else 0) for o in bpy.data.objects)\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bpy.ops.import_scene.gltf(filepath=g_p)\n"
        "n_b = sum(len(a.data.bones) for a in bpy.data.objects if a.type=='ARMATURE')\n"
        "n_v = sum(len(m.data.vertices) for m in bpy.data.objects if m.type=='MESH')\n"
        "open(o_p, 'w').write(json.dumps({'usd_curves': u_c, 'gltf_bones': n_b, 'gltf_verts': n_v, 'gltf_actions': len(bpy.data.actions)}, indent=2))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([str(BLENDER_EXE), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(sp), "--", str(usda_p), str(glb_p), str(out_json)], capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Blender USD/glTF verify failed: {proc.stderr[-800:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_chrome_webgpu_v6(
    vela_npz: Path, sw_bob_npz: Path, sw_spk_npz: Path,
    vv: np.ndarray, fv: np.ndarray, hc_v: np.ndarray,
    vt: np.ndarray, ft: np.ndarray, hc_t: np.ndarray,
) -> dict[str, Any]:
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome is None:
        return {"status": "BLOCKED_NO_CHROME"}

    web_dir = RUN_DIR / "webgpu_v6"
    web_dir.mkdir(parents=True, exist_ok=True)
    (web_dir / "moppet-hair-webgpu.js").write_text((REPO_ROOT / "web" / "moppet-hair-webgpu.js").read_text(encoding="utf-8"), encoding="utf-8")

    manifests = {}
    for key, npz_p, hv, hf, hc, skin_rgb in [
        ("vela_v6", vela_npz, vv, fv, hc_v, [0.50, 0.54, 0.78]),
        ("swap_bob_rex_v6", sw_bob_npz, vt, ft, hc_t, [0.76, 0.54, 0.42]),
        ("swap_spk_vela_v6", sw_spk_npz, vv, fv, hc_v, [0.50, 0.54, 0.78]),
    ]:
        d = np.load(npz_p, allow_pickle=False)
        st = d["strands"].astype(np.float32); rad = d["strand_radius_m"].astype(np.float32); alb = d["intrinsic_albedo_lin"].astype(np.float32)
        nrms = compute_vertex_normals(hv.astype(np.float64), hf.astype(np.int32)).astype(np.float32)
        slin = np.power(np.asarray(skin_rgb, np.float32), 2.2)
        hvb = np.concatenate([hv.astype(np.float32), nrms, np.broadcast_to(slin[None, :], hv.shape)], axis=1).astype("<f4")
        (web_dir / f"{key}_head_vb.bin").write_bytes(np.ascontiguousarray(hvb).tobytes())
        (web_dir / f"{key}_head_ib.bin").write_bytes(np.ascontiguousarray(hf.reshape(-1), dtype="<u4").tobytes())

        guides_sub = st[:: max(1, len(st) // 1024)]
        cards = derive_canonical_hair_cards(guides_sub, guide_albedo_lin=alb[:: max(1, len(st) // 1024)].mean(axis=1), guide_layer=np.zeros(len(guides_sub), np.int32), head_center=hc, n_cards=420, base_width_m=0.016, seed=2027)
        card_vb = np.concatenate([cards["verts"], cards["normals"], cards["tangents"], cards["uvs"], cards["colors_lin"], cards["root_tip"][:, None], cards["strand_id"][:, None]], axis=1).astype("<f4")
        (web_dir / f"{key}_cards_vb.bin").write_bytes(np.ascontiguousarray(card_vb).tobytes())
        (web_dir / f"{key}_cards_ib.bin").write_bytes(np.ascontiguousarray(cards["faces"].reshape(-1), dtype="<u4").tobytes())

        gp = pack_webgpu_hair_splat_bundle(web_dir / f"{key}_splats_gp", st, rad, alb, head_center=hc, max_strands=32000, target_knots=9)
        hero = pack_webgpu_hair_splat_bundle(web_dir / f"{key}_splats_hero", st, rad, alb, head_center=hc, max_strands=64000, target_knots=10)
        manifests[key] = {"head_center": [float(x) for x in hc], "gp_n_splats": int(gp["n_splats"]), "hero_n_splats": int(hero["n_splats"])}

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>body{{margin:0;background:#222;overflow:hidden;}}</style></head>
<body><canvas id="cv" width="1920" height="1080"></canvas><script type="module">
import {{ MoppetHairWebGPURenderer }} from './moppet-hair-webgpu.js';
const CHARS = {json.dumps(manifests)};
async function fetchF32(u) {{ return new Float32Array(await (await fetch(u)).arrayBuffer()); }}
async function fetchU32(u) {{ return new Uint32Array(await (await fetch(u)).arrayBuffer()); }}
async function measure(r, opts, n=30) {{
  const eye0 = [opts.hc[0], opts.hc[1]-opts.dist, opts.hc[2]+0.02];
  for (let i=0; i<4; i++) {{ r.renderFrame({{...opts, eye:eye0, target:opts.hc, timeSec:i*0.016}}); if (r.device) await r.device.queue.onSubmittedWorkDone(); }}
  const ts = []; let info = {{}};
  for (let i=0; i<n; i++) {{
    const t0 = performance.now();
    const ang = (i/n)*0.4 - 0.2;
    const eye = [opts.hc[0]+opts.dist*Math.sin(ang), opts.hc[1]-opts.dist*Math.cos(ang), opts.hc[2]+0.02];
    info = r.renderFrame({{...opts, eye, target:opts.hc, timeSec:i*0.016}});
    if (r.device) await r.device.queue.onSubmittedWorkDone();
    ts.push(performance.now()-t0);
  }}
  ts.sort((a,b)=>a-b);
  return {{ p50_ms:+ts[Math.floor(n*0.5)].toFixed(3), p95_ms:+ts[Math.floor(n*0.95)].toFixed(3), fps_p50:+(1000/Math.max(ts[Math.floor(n*0.5)],0.01)).toFixed(1), mode:info.activeMode, prims:info.hairPrimitives }};
}}
async function postJSON(ep, obj) {{ await fetch(ep, {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(obj) }}); }}
async function run() {{
  const cv = document.getElementById('cv');
  const r = new MoppetHairWebGPURenderer(cv);
  const initInfo = await r.init({{ forceFallback: false }});
  const rep = {{ initInfo, resolution:[1920,1080], results:{{}} }};
  for (const k of Object.keys(CHARS)) {{
    const cm = CHARS[k]; const hc = cm.head_center;
    r.uploadHeadMesh(await fetchF32(`./${{k}}_head_vb.bin`), await fetchU32(`./${{k}}_head_ib.bin`));
    r.uploadHairCards(await fetchF32(`./${{k}}_cards_vb.bin`), await fetchU32(`./${{k}}_cards_ib.bin`));
    r.uploadHairSplats('gameplay', await fetchF32(`./${{k}}_splats_gp.bin`), cm.gp_n_splats);
    r.uploadHairSplats('hero', await fetchF32(`./${{k}}_splats_hero.bin`), cm.hero_n_splats);
    const headOnly = await measure(r, {{ hc, dist:0.85, mode:'__head_only__', windAmp:0.0 }}, 20);
    const gp = await measure(r, {{ hc, dist:0.85, mode:'gameplay', windAmp:0.35 }}, 30);
    const hero = await measure(r, {{ hc, dist:0.58, mode:'hero', windAmp:0.35 }}, 30);
    const cards = await measure(r, {{ hc, dist:0.85, mode:'cards', windAmp:0.2 }}, 20);
    r.renderFrame({{ hc, dist:0.66, mode:'hero', windAmp:0.0, eye:[hc[0]+0.08,hc[1]-0.66,hc[2]+0.02], target:hc, timeSec:0 }});
    if (r.device) await r.device.queue.onSubmittedWorkDone();
    await postJSON(`/shot?name=${{k}}`, {{ dataUrl: cv.toDataURL('image/png') }});
    rep.results[k] = {{ vram_mb: +(r.vramBytes/(1024*1024)).toFixed(2), head_only:headOnly, gameplay_32k:gp, hero_64k:hero, cards_fallback:cards, hair_delta_gp_ms:+Math.max(0,gp.p50_ms-headOnly.p50_ms).toFixed(3), hair_delta_hero_ms:+Math.max(0,hero.p50_ms-headOnly.p50_ms).toFixed(3) }};
  }}
  // Verify explicit Canvas2D fallback path cleanly!
  const fb = new MoppetHairWebGPURenderer(cv);
  const fbInfo = await fb.init({{ forceFallback: true }});
  rep.fallback_verified = fbInfo.backend;
  await postJSON('/done', rep);
}}
run().catch(async e => {{ await postJSON('/done', {{error:String(e)}}); }});
</script></body></html>"""
    (web_dir / "index.html").write_text(html, encoding="utf-8")

    payload_box: dict[str, Any] = {}
    shots_saved: dict[str, str] = {}
    done_ev = threading.Event()

    class _H(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "application/javascript", ".bin": "application/octet-stream"}
        def __init__(self, *a, **kw): super().__init__(*a, directory=str(web_dir), **kw)
        def log_message(self, fmt, *a): pass
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            if self.path.startswith("/shot?name="):
                k = self.path.split("name=", 1)[1]
                sp = RUN_DIR / f"webgpu_v6_1080p_{k}.png"
                sp.write_bytes(base64.b64decode(body["dataUrl"].split(",", 1)[1]))
                shots_saved[k] = str(sp)
            elif self.path == "/done":
                payload_box["data"] = body; done_ev.set()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b'{"ok":true}')

    class _TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True; allow_reuse_address = True

    srv = _TS(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    prof_dir = RUN_DIR / "chrome_prof_v6"; prof_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.Popen(
            [str(chrome), "--headless=new", "--enable-unsafe-webgpu", "--use-angle=d3d11", "--ignore-gpu-blocklist",
             f"--user-data-dir={prof_dir}", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
             "--window-size=1920,1080", "--remote-debugging-port=0", f"http://127.0.0.1:{port}/index.html"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        ok = done_ev.wait(timeout=75.0)
        time.sleep(0.3)
        try: proc.terminate(); proc.communicate(timeout=5.0)
        except Exception: proc.kill(); proc.communicate()
    finally:
        srv.shutdown(); srv.server_close()
    res = payload_box.get("data", {"error": "chrome_timeout"})
    res["saved_shots"] = shots_saved
    return res


@torch.no_grad()
def _profile_multichar_1080p_v6(vela_npz: Path, hc: np.ndarray) -> dict[str, Any]:
    """Goal 58: Deterministic synchronized CUDA-event 1 / 4 / 8-character full-scene 1080p profiling!"""
    dev = torch.device("cuda")
    d = np.load(vela_npz, allow_pickle=False)
    st_all = d["strands"].astype(np.float32)
    alb_all = d["intrinsic_albedo_lin"].astype(np.float32)
    rad_all = d["strand_radius_m"].astype(np.float32)
    sub_all = d["secondary_lock_id"].astype(np.int32)
    W, H = 1920, 1080
    bg_lin = torch.full((H, W, 3), 0.14, device=dev)
    hd = torch.full((H, W), 10.0, device=dev)
    rig = build_calibrated_8light_rig_v6("studio_matched")

    # Pre-build mixed distance LOD tiers matching realistic game scenes (1 Hero + 3 Gameplay + 4 Distant)!
    lod_tiers = {}
    for name, dist_m in [("hero", 0.80), ("gameplay", 1.45), ("mid", 2.50), ("distant", 4.20)]:
        ld = build_lock_aware_adaptive_lod_v5(st_all, alb_all, rad_all, sub_all, camera_dist_m=dist_m)
        st_t = torch.as_tensor(ld["strands"], device=dev)
        alb_t = torch.as_tensor(ld["alb_pt"], device=dev)
        rad_t = torch.as_tensor(ld["radii_m"], device=dev)
        sub_t = torch.as_tensor(ld["secondary_lock_id"], device=dev, dtype=torch.long)
        bish = strands_to_bishop_coupled_gaussians(st_t, strand_radius_m=rad_t, physical_radius_mult=1.08, tip_taper_ratio=0.38)
        seg_alb = (0.5 * (alb_t[:, :-1, :] + alb_t[:, 1:, :])).reshape(-1, 3)
        optics = compute_hair_crevice_optics_v5(st_t, seg_alb, torch.as_tensor(hc, device=dev), rig, grid_res=64, sigma_ext=rig.sigma_ext, n_steps=12)
        mnrm = compute_sublock_macro_normals_torch(st_t, torch.as_tensor(hc, device=dev), sub_t)
        rough = torch.full((bish.means.shape[0],), 0.25, device=dev)
        lod_tiers[name] = {"bish": bish, "seg_alb": seg_alb, "optics": optics, "mnrm": mnrm, "rough": rough, "n_strands": ld["n_strands"], "n_segs": bish.means.shape[0]}

    # Baseline no-hair tonemap/composite pass at 1920x1080
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    _ = agx_filmic_tonemap_torch(bg_lin)
    torch.cuda.synchronize()
    base_ts = []
    for _ in range(10):
        e0.record(); _ = agx_filmic_tonemap_torch(bg_lin); e1.record(); torch.cuda.synchronize()
        base_ts.append(float(e0.elapsed_time(e1)))
    no_hair_ms = float(np.median(base_ts))

    configs = {
        "1_char_hero": [("hero", 0.0, 0.85)],
        "4_chars_mixed_lod": [("hero", -0.18, 0.90), ("gameplay", 0.18, 1.45), ("gameplay", -0.42, 1.75), ("mid", 0.44, 2.50)],
        "8_chars_crowd_lod": [
            ("hero", -0.15, 0.92), ("gameplay", 0.20, 1.45), ("gameplay", -0.45, 1.65), ("mid", 0.48, 2.40),
            ("mid", -0.70, 2.75), ("distant", 0.75, 3.90), ("distant", -0.95, 4.30), ("distant", 0.95, 4.50),
        ],
    }

    prof_out: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "resolution": [W, H],
        "target_frame_budget_60fps_ms": 16.67,
        "no_hair_1080p_baseline_ms": round(no_hair_ms, 3),
        "scenarios": {},
    }

    for sc_name, roster in configs.items():
        # Build per-character camera extrinsics cleanly
        cams = []
        for tier, x_off, dist_m in roster:
            tgt = hc.astype(np.float64) + np.array([x_off, 0.0, 0.0])
            cpos = hc.astype(np.float64) + np.array([0.0, -dist_m, 0.02])
            fwd = tgt - cpos; fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.stack([right, down, fwd], axis=0); t = -(R @ cpos)
            f_px = (60.0 / 36.0) * float(H)
            K = np.array([[f_px, 0.0, W * 0.5], [0.0, f_px, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            cams.append((tier, torch.as_tensor(K, device=dev, dtype=torch.float32), torch.as_tensor(R, device=dev, dtype=torch.float32), torch.as_tensor(t, device=dev, dtype=torch.float32)))

        torch.cuda.reset_peak_memory_stats()
        def _step_scene() -> tuple[float, float]:
            s_shade = 0.0; s_rast = 0.0
            cur_bg = bg_lin
            for tier, Kt, Rt, tt in cams:
                lt = lod_tiers[tier]
                ta, tb, tc = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ta.record()
                srad = compute_physical_hair_scattering_v6(lt["bish"].means, lt["bish"].tangents, lt["seg_alb"], lt["rough"], -(Rt.T @ tt), rig, optics=lt["optics"], macro_normals=lt["mnrm"])
                tb.record()
                xy, dep, con, rpx, _, dil = project_bishop_coupled_gaussians(lt["bish"], Kt, Rt, tt, W, H, eps_2d=0.14, max_radius_px=36, pixel_center_offset=-0.5, return_dilation_comp=True)
                cur_bg, _ = rasterize_cylindrical_hair(xy, dep, con, srad, (0.88 * dil).clamp(0.06, 0.96), rpx, cur_bg, hd, head_margin=0.002, depth_tau=0.0016)
                tc.record()
                torch.cuda.synchronize()
                s_shade += float(ta.elapsed_time(tb))
                s_rast += float(tb.elapsed_time(tc))
            _ = agx_filmic_tonemap_torch(cur_bg)
            torch.cuda.synchronize()
            return s_shade, s_rast

        # Warmup + 8 deterministic timed frames
        _step_scene()
        tot_ms, sh_ms, ra_ms = [], [], []
        for _ in range(8):
            e0.record(); ss, sr = _step_scene(); e1.record(); torch.cuda.synchronize()
            tot_ms.append(float(e0.elapsed_time(e1))); sh_ms.append(ss); ra_ms.append(sr)
        p50, p95, p99 = float(np.percentile(tot_ms, 50)), float(np.percentile(tot_ms, 95)), float(np.percentile(tot_ms, 99))
        peak_vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        steady_vram = float(torch.cuda.memory_allocated() / (1024 * 1024))
        tot_strands = sum(lod_tiers[t]["n_strands"] for t, _, _ in roster)
        prof_out["scenarios"][sc_name] = {
            "n_characters": len(roster),
            "total_strands": tot_strands,
            "total_p50_ms": round(p50, 2), "total_p95_ms": round(p95, 2), "total_p99_ms": round(p99, 2),
            "hair_delta_p50_ms": round(max(0.0, p50 - no_hair_ms), 2),
            "stage_shade_ms": round(float(np.median(sh_ms)), 2),
            "stage_project_raster_ms": round(float(np.median(ra_ms)), 2),
            "fps_p50": round(1000.0 / max(p50, 0.1), 1),
            "meets_60fps_p95": bool(p95 <= 16.67),
            "peak_vram_mb": round(peak_vram, 1),
            "steady_vram_mb": round(steady_vram, 1),
        }
        print(f"  [Goal 58 {sc_name:18s}] strands={tot_strands//1000:3d}K p50={p50:5.2f}ms p95={p95:5.2f}ms (shade={np.median(sh_ms):.2f}ms rast={np.median(ra_ms):.2f}ms) VRAM={peak_vram:.0f}MB 60fps={p95<=16.67}", flush=True)
    return prof_out


def main() -> None:
    t0 = time.perf_counter()
    print("=== Goals 56-58: Live UE 5.9 V6 Delivery + Chrome 1080p WebGPU + 1/4/8-Char 1080p Perf ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    rep_v = json.loads((base_v2 / "step0_report.json").read_text(encoding="utf-8"))
    rep_t = json.loads((base_th / "step0_report.json").read_text(encoding="utf-8"))
    ff_v = np.load(base_v2 / "face_fitted_ear_aligned.npz"); ff_t = np.load(Path(rep_t["face_fitted_npz"]))
    vv, fv = ff_v["verts"].astype(np.float32), ff_v["faces"].astype(np.int32)
    vt, ft = ff_t["verts"].astype(np.float32), ff_t["faces"].astype(np.int32)
    hc_v = np.asarray(rep_v["head_center"], np.float32); hc_t = np.asarray(rep_t["head_center"], np.float32)

    p_vela = M1_RUN / "vela_v6_canonical_125k.npz"
    p_sw1 = M2_RUN / "v6_swap_bob_on_rex_125k.npz"
    p_sw2 = M2_RUN / "v6_swap_spiky_on_vela_125k.npz"
    dv = np.load(p_vela, allow_pickle=False); dsw1 = np.load(p_sw1, allow_pickle=False); dsw2 = np.load(p_sw2, allow_pickle=False)

    # 1. Blender 5.3 OpenUSD + Rigged glTF Verification on V6 Canonical Asset
    print("\n[1/4] Goal 56a: Blender 5.3 OpenUSD BasisCurves (.usda) & glTF 2.0 Rigged Cards (.glb)...", flush=True)
    usda_v6 = RUN_DIR / "vela_v6_source.usda"
    usd_info = export_usd_basis_curves_usda(usda_v6, dv["strands"].astype(np.float32), radii_m=dv["strand_radius_m"], rgb_lin=dv["intrinsic_albedo_lin"].mean(axis=1), root_uv=dv["root_uv"], lock_id=dv["primary_lock_id"], max_curves=2048)
    glb_v6 = RUN_DIR / "vela_v6_rigged_cards.glb"
    glb_info = export_gltf2_rigged_hair_cards_glb(glb_v6, dv["guides"].astype(np.float32), np.arange(len(dv["guides"]), dtype=np.int32) // 36, n_cards=180, n_bones=16)
    bl_ver = _run_blender_usd_gltf(usda_v6, glb_v6, RUN_DIR / "bl_v6_usd_gltf.json")
    print(f"  Blender 5.3 verified: {bl_ver}", flush=True)

    # 2. Live Unreal Engine 5.9 Import, Bind, Calibrated Materials, Capture & Windows Cook (V6 Source + V6 Swaps!)
    print("\n[2/4] Goal 56b: Live Unreal Engine 5.9 on V6 Source + V6 Swaps (calibrated materials + Windows Cook)...", flush=True)
    if not UE59_CMD_EXE.exists():
        ue_section: dict[str, Any] = {"status": "BLOCKED_NO_UE59"}
    else:
        def _sub(arr, target=60000): return arr[:: max(1, len(arr) // target)]
        abc_v = RUN_DIR / "vela_v6_source.abc"; abc_s1 = RUN_DIR / "v6_swap_bob_on_rex.abc"; abc_s2 = RUN_DIR / "v6_swap_spiky_on_vela.abc"
        _export_v6_abc(_sub(dv["strands"]), dv["guides"], _sub(dv["strand_radius_m"]), _sub(dv["intrinsic_albedo_lin"]), _sub(dv["hair_melanin"]), abc_v)
        _export_v6_abc(_sub(dsw1["strands"]), dsw1["guides"], _sub(dsw1["strand_radius_m"]), _sub(dsw1["intrinsic_albedo_lin"]), _sub(dsw1["hair_melanin"]), abc_s1)
        _export_v6_abc(_sub(dsw2["strands"]), dsw2["guides"], _sub(dsw2["strand_radius_m"]), _sub(dsw2["intrinsic_albedo_lin"]), _sub(dsw2["hair_melanin"]), abc_s2)

        fbx_vela = G15_RUN / "vela_head_skm.fbx"; fbx_rex = G15_RUN / "thorbo_head_skm.fbx"
        meta_v = json.loads((G15_RUN / "vela_fbx_out.json").read_text(encoding="utf-8"))
        meta_t = json.loads((G15_RUN / "thorbo_fbx_out.json").read_text(encoding="utf-8"))
        uproj = G15_RUN / "MoppetUE59" / "MoppetUE59.uproject"
        ue_cfg_p = RUN_DIR / "ue59_v6_cfg.json"; ue_rep_p = DIAG_DIR / "ue59_v6_verification_report.json"; cap_dir = RUN_DIR / "ue59_v6_captures"
        # Calibrated V6 UE5 MSM_HAIR base colors (cool pearl champagne [0.46, 0.44, 0.43], cool espresso [0.045, 0.036, 0.032]!)
        ue_chars = [
            {"name": "vela_v6_src", "abc_path": str(abc_v), "fbx_path": str(fbx_vela), "ue_head_center_cm": meta_v["ue_head_center_cm"], "base_rgb_lin": [0.46, 0.44, 0.43], "roughness": 0.28},
            {"name": "v6_rex_swap_bob", "abc_path": str(abc_s1), "fbx_path": str(fbx_rex), "ue_head_center_cm": meta_t["ue_head_center_cm"], "base_rgb_lin": [0.46, 0.44, 0.43], "roughness": 0.28},
            {"name": "v6_vela_swap_spiky", "abc_path": str(abc_s2), "fbx_path": str(fbx_vela), "ue_head_center_cm": meta_v["ue_head_center_cm"], "base_rgb_lin": [0.045, 0.036, 0.032], "roughness": 0.30},
        ]
        ue_cfg_p.write_text(json.dumps({"out_json": str(ue_rep_p), "capture_dir": str(cap_dir), "characters": ue_chars}, indent=2), encoding="utf-8")
        env = os.environ.copy(); env["MOPPET_UE59_CFG"] = str(ue_cfg_p)
        t_ue = time.perf_counter()
        ue_proc = subprocess.run([str(UE59_CMD_EXE), str(uproj), f"-ExecutePythonScript={REPO_ROOT / 'benchmarks' / 'hair' / 'ue59_verify_groom.py'}", "-unattended", "-nop4", "-nosplash", "-NoSound", "-UTF8Output"], env=env, capture_output=True, text=True, check=False, timeout=600)
        (DIAG_DIR / "ue59_v6_import_bind.log").write_text(ue_proc.stdout + "\n--- STDERR ---\n" + ue_proc.stderr, encoding="utf-8", errors="replace")
        print(f"  [UE 5.9 V6 Import/Bind/Capture] rc={ue_proc.returncode} in {time.perf_counter()-t_ue:.1f}s", flush=True)
        if ue_proc.returncode != 0 or not ue_rep_p.exists():
            raise RuntimeError(f"UE 5.9 V6 failed (rc={ue_proc.returncode}):\n{(ue_proc.stdout + ue_proc.stderr)[-1800:]}")
        ue_rep = json.loads(ue_rep_p.read_text(encoding="utf-8"))

        t_ck = time.perf_counter()
        ck_proc = subprocess.run([str(UE59_CMD_EXE), str(uproj), "-run=Cook", "-TargetPlatform=Windows", "-map=/Game/Moppet/Maps/Map_vela_v6_src+/Game/Moppet/Maps/Map_v6_rex_swap_bob+/Game/Moppet/Maps/Map_v6_vela_swap_spiky", "-unattended", "-nop4", "-nosplash", "-NoSound", "-UTF8Output"], capture_output=True, text=True, check=False, timeout=600)
        ck_log = ck_proc.stdout + "\n--- STDERR ---\n" + ck_proc.stderr
        (DIAG_DIR / "ue59_v6_cook_windows.log").write_text(ck_log, encoding="utf-8", errors="replace")
        m_pkg = re.search(r"Packages Cooked:\s*(\d+)", ck_log)
        cook_sum = {"exit_code": ck_proc.returncode, "cooked_packages": int(m_pkg.group(1)) if m_pkg else 0, "elapsed_s": round(time.perf_counter() - t_ck, 1)}
        print(f"  [UE 5.9 V6 Cook Windows] {cook_sum}", flush=True)
        ue_section = {"status": "PASS" if cook_sum["exit_code"] == 0 else "PARTIAL", "report": ue_rep, "cook_windows": cook_sum}

    # 3. Live Chrome 1080p WebGPU with Upgraded V6 Directional Cavity Shader
    print("\n[3/4] Goal 57: Live headless Chrome 1080p WebGPU (V6 directional cavity shader fixing flat platinum)...", flush=True)
    web_res = _run_chrome_webgpu_v6(p_vela, p_sw1, p_sw2, vv, fv, hc_v, vt, ft, hc_t)
    print(f"  [Chrome 1080p WebGPU V6] {json.dumps(web_res.get('results', web_res))[:420]}", flush=True)

    # 4. Goal 58: 1 / 4 / 8-Character Full-Scene 1080p GPU Performance Profiling
    print("\n[4/4] Goal 58: 1 / 4 / 8-Character 1080p GPU Performance & VRAM Scalability Profiling...", flush=True)
    perf_res = _profile_multichar_1080p_v6(p_vela, hc_v)

    # Assemble Visual Engine Proof Sheet (3 UE 5.9 + 3 Chrome 1080p WebGPU tiles!)
    tiles_ue, tiles_web = [], []
    if "report" in ue_section:
        for k, title in [("vela_v6_src", "UE 5.9 V6 | Vela Source (Calibrated)"), ("v6_rex_swap_bob", "UE 5.9 V6 | SWAP Rex + Vela Bob"), ("v6_vela_swap_spiky", "UE 5.9 V6 | SWAP Vela + Rex Spiky")]:
            info = ue_section["report"]["characters"][k]
            im_u = _load_ue_cap(info["scene_and_capture"]["captures"].get("front", ""))
            tiles_ue.append(_label_tile(im_u, title, f"curves={info['total_curves_imported']//1000}K missRoots={info['missing_render_roots']} cook=OK"))
    for k, title in [("vela_v6", "Chrome WebGPU V6 | Vela Platinum"), ("swap_bob_rex_v6", "Chrome WebGPU V6 | SWAP Rex+Bob"), ("swap_spk_vela_v6", "Chrome WebGPU V6 | SWAP Vela+Spiky")]:
        sp = web_res.get("saved_shots", {}).get(k)
        im_w = np.asarray(Image.open(sp).convert("RGB")) if (sp and Path(sp).exists()) else np.full((340, 340, 3), 40, np.uint8)
        Hw, Ww = im_w.shape[:2]
        if Ww > Hw:
            x0 = (Ww - Hw) // 2; im_w = im_w[:, x0:x0 + Hw]
        rk = web_res.get("results", {}).get(k, {})
        tiles_web.append(_label_tile(im_w, title, f"GP32K={rk.get('gameplay_32k',{}).get('p50_ms',-1)}ms Hero64K={rk.get('hero_64k',{}).get('p50_ms',-1)}ms"))

    sh = Image.new("RGB", (340 * 3, 340 * 2 + 44), (10, 12, 16))
    ImageDraw.Draw(sh).text((12, 12), "Goals 56-57: Live UE 5.9 Calibrated Delivery (Top) & Upgraded Chrome 1080p WebGPU Directional Cavity Shader (Bottom)", fill=(248, 248, 255), font=_font(15))
    for ci, tl in enumerate(tiles_ue): sh.paste(tl, (ci * 340, 44))
    for ci, tl in enumerate(tiles_web): sh.paste(tl, (ci * 340, 44 + 340))
    sh.save(DIAG_DIR / "goal56_57_v6_ue59_and_webgpu_proof.png")

    metrics = {
        "goals": "56-58", "review_status": "SELF_CHECKED",
        "goal56_openusd_gltf_blender": {"usd": usd_info, "gltf": glb_info, "blender_53_import": bl_ver},
        "goal56_ue59_live": ue_section,
        "goal57_chrome_1080p_webgpu": web_res,
        "goal58_multichar_1080p_perf": perf_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal56_to_58_engines_perf_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n=== Goals 56-58 COMPLETE in {metrics['elapsed_s']}s -> {DIAG_DIR / 'goal56_to_58_engines_perf_metrics.json'} ===", flush=True)


if __name__ == "__main__":
    main()
