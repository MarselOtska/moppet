#!/usr/bin/env node
/**
 * Plan V4 A06 Runtime Fixture — Dynamic Bilateral Wrinkles, Neutral Lab ΔE, Normal Delta,
 * Asymmetry Isolation, 3-DOF Neck Articulation, and Timed Phoneme Speech (CB-12, CB-13, CB-14).
 *
 * Uses deterministic WebGPU rendering (`rig.setEnabled(false)` to disable animated film grain
 * while keeping full 5-light studio rig, IBL, tone mapping, and TSL skin shaders), 2-px-eroded
 * skin-only mesh-ID masking (excluding dithered facial_hair/brow/lash cards), and exact
 * screen-space `wrinkle_mask` AOVs (`R=brow/squint`, `G=forehead`, `B=smile/nasolabial`).
 *
 * Emits verified `moppet.v4.evidence/1` records into `quality/aaa2027/v4/runtime/evidence/v4-a06-staged/`:
 *   - A06.wrinkle.neutral_lab_de   (<= 0.5 CIE76 Lab ΔE across 5 lighting rigs, ON vs OFF + negative control)
 *   - A06.wrinkle.normal_delta_deg (>= 2.5 deg worst-region shading-normal change across brow/frown/squint/smile)
 *   - A06.wrinkle.asymmetry_ratio  (>= 3.0 activated-hemisphere / opposite-hemisphere ratio across 4 one-sided controls)
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_STUDIO_URL,
  EVIDENCE_OUT_DIR,
  PYTHON_EXE,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const A06_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a06');
const A06_GLB = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a06_staged_d00', 'hero_lod0.glb');
const EVIDENCE_A06_DIR = resolve(EVIDENCE_OUT_DIR, 'v4-a06-staged');

function computeSkinLabDe(imgOnPath, imgOffPath, meshIdPngPath) {
  const py = `
import json, sys
import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64) / 255.0
b = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.float64) / 255.0
mid = np.asarray(Image.open(sys.argv[3]).convert('RGB'), dtype=np.int16)
H, W = mid.shape[:2]
# Extract exact rendered (post-tonemap) skin mesh-ID RGB via mode of upper-forehead center crop
crop = mid[int(0.22 * H):int(0.38 * H), int(0.44 * W):int(0.56 * W)].reshape(-1, 3)
uniq, cnts = np.unique(crop, axis=0, return_counts=True)
skin_rgb = uniq[int(np.argmax(cnts))]
skin = (np.abs(mid - skin_rgb[None, None, :]).max(axis=-1) <= 8)
# Erode 2 px to exclude anti-aliased silhouette / facial-hair card overlap edges
for _ in range(2):
    skin = (
        skin
        & np.roll(skin, 1, axis=0) & np.roll(skin, -1, axis=0)
        & np.roll(skin, 1, axis=1) & np.roll(skin, -1, axis=1)
    )
skin[:3, :] = False; skin[-3:, :] = False; skin[:, :3] = False; skin[:, -3:] = False
assert int(skin.sum()) >= 50000, f"Unexpectedly small skin mask: {int(skin.sum())} for rgb={skin_rgb.tolist()}"

def srgb_to_lab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    X = lin[...,0]*0.4124564 + lin[...,1]*0.3575761 + lin[...,2]*0.1804375
    Y = lin[...,0]*0.2126729 + lin[...,1]*0.7151522 + lin[...,2]*0.0721750
    Z = lin[...,0]*0.0193339 + lin[...,1]*0.1191920 + lin[...,2]*0.9503041
    def f(t):
        return np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(X / 0.95047), f(Y / 1.00000), f(Z / 1.08883)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)

de = np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b), axis=-1)
s_de = de[skin]
print(json.dumps({
    "skin_rgb": skin_rgb.tolist(),
    "skin_pixels": int(skin.sum()),
    "mean_lab_de": round(float(s_de.mean()), 6),
    "p95_lab_de": round(float(np.percentile(s_de, 95)), 6),
    "p99_lab_de": round(float(np.percentile(s_de, 99)), 6),
    "max_lab_de": round(float(s_de.max()), 6),
}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, imgOnPath, imgOffPath, meshIdPngPath], { encoding: 'utf-8' }));
}

function measureSkinNormalDeltaAndAsymmetry({
  imgOnPath,
  imgOffPath,
  meshIdPngPath,
  regionMaskPngPath = '',
  regionChannel = -1,
  diffOutPath,
  expectedSide = 'both',
}) {
  const py = `
import json, sys
import numpy as np
from PIL import Image

a_u8 = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64)
b_u8 = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.float64)
mid_img = np.asarray(Image.open(sys.argv[3]).convert('RGB'), dtype=np.int16)
rm_path = sys.argv[4]
rm_ch = int(sys.argv[5])
diff_out = sys.argv[6]
expected_side = sys.argv[7]

H, W = mid_img.shape[:2]
crop = mid_img[int(0.18 * H):int(0.36 * H), int(0.42 * W):int(0.58 * W)].reshape(-1, 3)
uniq, cnts = np.unique(crop, axis=0, return_counts=True)
skin_rgb = uniq[int(np.argmax(cnts))]
skin = (np.abs(mid_img - skin_rgb[None, None, :]).max(axis=-1) <= 8)
for _ in range(2):
    skin = (
        skin
        & np.roll(skin, 1, axis=0) & np.roll(skin, -1, axis=0)
        & np.roll(skin, 1, axis=1) & np.roll(skin, -1, axis=1)
    )
skin[:3, :] = False; skin[-3:, :] = False; skin[:, :3] = False; skin[:, -3:] = False
assert int(skin.sum()) >= 50000, f"Unexpectedly small skin mask: {int(skin.sum())} for rgb={skin_rgb.tolist()}"

na_raw = (a_u8 / 255.0) * 2.0 - 1.0
nb_raw = (b_u8 / 255.0) * 2.0 - 1.0
na = na_raw / np.maximum(np.linalg.norm(na_raw, axis=-1, keepdims=True), 1e-8)
nb = nb_raw / np.maximum(np.linalg.norm(nb_raw, axis=-1, keepdims=True), 1e-8)
dot = np.clip((na * nb).sum(axis=-1), -1.0, 1.0)
ang = np.degrees(np.arccos(dot))
ang[~skin] = 0.0

# Save pure skin-masked angular heatmap diff PNG (15 deg -> full bright)
vis = np.clip(ang / 15.0, 0.0, 1.0)
rgb_vis = np.stack([vis, np.clip(vis * 0.65, 0.0, 1.0), np.clip(vis * 0.25, 0.0, 1.0)], axis=-1)
Image.fromarray((rgb_vis * 255.0).astype(np.uint8)).save(diff_out)

# Active wrinkle region stats: intersect pure skin mask with screen-space wrinkle_mask channel (or active creases > 0.5 deg)
region_pixels = 0
mean_region_deg = 0.0
p90_region_deg = 0.0
core_pixels = 0
mean_core_deg = 0.0
p90_core_deg = 0.0
if rm_path and rm_ch in (0, 1, 2):
    rm = np.asarray(Image.open(rm_path).convert('RGB'), dtype=np.float64) / 255.0
    reg = skin & (rm[..., rm_ch] > 0.35)
    core = skin & (rm[..., rm_ch] > 0.35) & (ang > 0.5)
    region_pixels = int(reg.sum())
    core_pixels = int(core.sum())
    if region_pixels > 0:
        mean_region_deg = float(ang[reg].mean())
        p90_region_deg = float(np.percentile(ang[reg], 90))
    if core_pixels > 0:
        mean_core_deg = float(ang[core].mean())
        p90_core_deg = float(np.percentile(ang[core], 90))

active = skin & (ang > 0.5)
n_act = int(active.sum())
mean_act = float(ang[active].mean()) if n_act > 0 else 0.0
p90_act = float(np.percentile(ang[active], 90)) if n_act > 0 else 0.0
max_act = float(ang[active].max()) if n_act > 0 else 0.0

H, W = ang.shape
mid_x = W // 2
# Camera at +Z looking at origin -> character LEFT (+X) is image RIGHT (x > mid_x + 16), character RIGHT (-X) is image LEFT (x < mid_x - 16)
right_img = np.zeros((H, W), dtype=bool)
right_img[:, mid_x + 16 :] = True
left_img = np.zeros((H, W), dtype=bool)
left_img[:, : mid_x - 16] = True

char_left_energy = float(ang[skin & right_img].sum())
char_right_energy = float(ang[skin & left_img].sum())
char_left_active = int((active & right_img).sum())
char_right_active = int((active & left_img).sum())

if expected_side == 'left':
    asym_ratio = char_left_energy / max(char_right_energy, 1e-3)
elif expected_side == 'right':
    asym_ratio = char_right_energy / max(char_left_energy, 1e-3)
else:
    hi = max(char_left_energy, char_right_energy)
    lo = min(char_left_energy, char_right_energy)
    asym_ratio = hi / max(lo, 1e-3)

print(json.dumps({
    "skin_pixels": int(skin.sum()),
    "region_pixels": region_pixels,
    "mean_region_deg": round(mean_region_deg, 4),
    "p90_region_deg": round(p90_region_deg, 4),
    "core_pixels": core_pixels,
    "mean_core_deg": round(mean_core_deg, 4),
    "p90_core_deg": round(p90_core_deg, 4),
    "active_pixels": n_act,
    "mean_active_deg": round(mean_act, 4),
    "p90_active_deg": round(p90_act, 4),
    "max_active_deg": round(max_act, 4),
    "char_left_energy": round(char_left_energy, 2),
    "char_right_energy": round(char_right_energy, 2),
    "char_left_active_px": char_left_active,
    "char_right_active_px": char_right_active,
    "asymmetry_ratio": round(float(asym_ratio), 4),
}))
`;
  return JSON.parse(
    execFileSync(
      PYTHON_EXE,
      ['-c', py, imgOnPath, imgOffPath, meshIdPngPath, regionMaskPngPath, String(regionChannel), diffOutPath, expectedSide],
      { encoding: 'utf-8' },
    ),
  );
}

async function setRigPostEnabled(page, enabled) {
  await page.evaluate((on) => {
    if (window.__v4State?.rig) window.__v4State.rig.setEnabled(on);
  }, enabled);
  await settleFrames(page, 4);
}

async function setSkinWrinkleEnabled(page, enabled) {
  await page.evaluate((on) => {
    const ctrls = [window.__v4State?.materialCtrl, ...(window.__v4State?.extraMaterialCtrls || [])].filter(Boolean);
    for (const c of ctrls) {
      for (const m of c.skinMaterials || []) {
        const u = m.userData?.moppetWebGPU?.uniforms;
        if (!u) continue;
        if (u.uWrinkleNormalStrength) u.uWrinkleNormalStrength.value = on ? 0.90 : 0.0;
        if (u.uWrinkleFlowStrength) u.uWrinkleFlowStrength.value = on ? 0.12 : 0.0;
      }
    }
  }, enabled);
  await settleFrames(page, 4);
}

async function captureSkinMeshId(page, outPng) {
  const legend = await page.evaluate(() => {
    if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
    return window.__moppetStudio.setMeshIdMode(true);
  });
  await settleFrames(page, 4);
  await page.screenshot({ path: outPng });
  await page.evaluate(() => {
    window.__moppetStudio.setMeshIdMode(false);
  });
  await settleFrames(page, 3);
  const skinEntry = Object.entries(legend || {}).find(([k]) => k.toLowerCase().includes('body'));
  if (!skinEntry) throw new Error(`Skin/body mesh ID missing from legend: ${JSON.stringify(legend)}`);
  return { maskPng: outPng, skinHex: skinEntry[1] };
}

async function setFaceWrinkleCamera(page, distM = 0.44) {
  await page.evaluate((dist) => {
    const st = window.__v4State;
    const T = window.__v4Three;
    if (!st?.camera || !st?.controls) return;
    const target = st.headCenter ? st.headCenter.clone() : new T.Vector3(0, 1.62, 0.02);
    target.y += 0.015;
    st.camera.position.set(target.x, target.y, target.z + dist);
    st.controls.target.copy(target);
    st.controls.update();
  }, distM);
  await settleFrames(page, 5);
}

async function main() {
  mkdirSync(A06_OUT_DIR, { recursive: true });
  mkdirSync(EVIDENCE_A06_DIR, { recursive: true });
  if (!existsSync(A06_GLB)) {
    throw new Error(`Missing staged A06 GLB: ${A06_GLB}`);
  }

  const studioUrl = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(A06_GLB)}`;
  const browser = await launchWebGpuBrowser();
  const context = await browser.newContext({ viewport: { width: 1024, height: 1024 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));

  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(studioUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), { timeout: 60000 });
    await hideStudioChrome(page);

    // 1. Neutral ΔE across all 5 canonical lighting rigs (deterministic direct WebGPU, skin-only mask) + negative control
    await page.evaluate(() => {
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setCameraPreset('front');
      window.__moppetStudio.resetNeutralPose();
    });
    await setRigPostEnabled(page, false);
    const neutralSkinMask = await captureSkinMeshId(page, resolve(A06_OUT_DIR, 'neutral_skin_meshid.png'));

    const lights = ['neutral', 'raking', 'backlight', 'daylight', 'dim'];
    const neutralByLight = {};
    let worstNeutralDe = 0.0;
    for (const lgt of lights) {
      await page.evaluate((l) => {
        window.__moppetStudio.setLightingPreset(l);
        window.__moppetStudio.setDebugMode('lit');
        window.__moppetStudio.resetNeutralPose();
        if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
      }, lgt);
      await setSkinWrinkleEnabled(page, true);
      const onPath = resolve(A06_OUT_DIR, `neutral_${lgt}_on.png`);
      await page.screenshot({ path: onPath });

      await setSkinWrinkleEnabled(page, false);
      const offPath = resolve(A06_OUT_DIR, `neutral_${lgt}_off.png`);
      await page.screenshot({ path: offPath });

      const stats = computeSkinLabDe(onPath, offPath, neutralSkinMask.maskPng);
      neutralByLight[lgt] = stats;
      worstNeutralDe = Math.max(worstNeutralDe, stats.max_lab_de);
    }

    // Deliberate negative control: leaked neutral wrinkle weight (0.85) MUST fail (> 0.5 Lab ΔE on skin!)
    await page.evaluate(() => {
      window.__moppetStudio.setLightingPreset('neutral');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setWrinkleWeights(0.85, 0.85, 0.85);
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
    });
    await setSkinWrinkleEnabled(page, true);
    const negLeakPath = resolve(A06_OUT_DIR, 'neutral_leaked_neg_control.png');
    await page.screenshot({ path: negLeakPath });
    const negLeakStats = computeSkinLabDe(
      negLeakPath,
      resolve(A06_OUT_DIR, 'neutral_neutral_off.png'),
      neutralSkinMask.maskPng,
    );

    // 2. Active shading-normal delta across 4 mandatory expressions (brow_raise, frown, squint, smile)
    await page.evaluate(() => {
      window.__moppetStudio.setLightingPreset('neutral');
      window.__moppetStudio.resetNeutralPose();
    });
    await setFaceWrinkleCamera(page, 0.44);

    const exprSpecs = [
      { name: 'brow_raise', ch: 1 },
      { name: 'frown', ch: 0 },
      { name: 'squint', ch: 0 },
      { name: 'smile', ch: 2 },
    ];
    const exprNormalStats = {};
    let minNormalDeltaDeg = 999.0;
    for (const ex of exprSpecs) {
      // Beauty lit render with full directed-lighting post
      await page.evaluate((e) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression(e);
        window.__moppetStudio.setDebugMode('lit');
        if (window.__v4State?.rig) window.__v4State.rig.setEnabled(true);
      }, ex.name);
      await setSkinWrinkleEnabled(page, true);
      await page.screenshot({ path: resolve(A06_OUT_DIR, `expr_${ex.name}_lit.png`) });

      // Deterministic skin mask + screen-space wrinkle region mask + normals ON vs OFF
      const skinM = await captureSkinMeshId(page, resolve(A06_OUT_DIR, `expr_${ex.name}_meshid.png`));
      await page.evaluate(() => {
        if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
        window.__moppetStudio.setDebugMode('masks');
      });
      await settleFrames(page, 4);
      const rmPng = resolve(A06_OUT_DIR, `expr_${ex.name}_regionmask.png`);
      await page.screenshot({ path: rmPng });

      await page.evaluate(() => window.__moppetStudio.setDebugMode('normals'));
      await setSkinWrinkleEnabled(page, true);
      const nOn = resolve(A06_OUT_DIR, `expr_${ex.name}_normals_on.png`);
      await page.screenshot({ path: nOn });

      await setSkinWrinkleEnabled(page, false);
      const nOff = resolve(A06_OUT_DIR, `expr_${ex.name}_normals_off.png`);
      await page.screenshot({ path: nOff });

      const diffPng = resolve(A06_OUT_DIR, `expr_${ex.name}_normals_diff.png`);
      const st = measureSkinNormalDeltaAndAsymmetry({
        imgOnPath: nOn,
        imgOffPath: nOff,
        meshIdPngPath: skinM.maskPng,
        regionMaskPngPath: rmPng,
        regionChannel: ex.ch,
        diffOutPath: diffPng,
        expectedSide: 'both',
      });
      exprNormalStats[ex.name] = st;
      minNormalDeltaDeg = Math.min(minNormalDeltaDeg, st.mean_core_deg);
    }

    // 3. Bilateral asymmetry isolation across 4 one-sided controls (skin-only deterministic AOV)
    const asymCases = [
      { name: 'mouthSmileLeft', weights: { mouthSmileLeft: 1.0 }, side: 'left' },
      { name: 'browOuterUpLeft', weights: { browOuterUpLeft: 1.0 }, side: 'left' },
      { name: 'eyeSquintRight', weights: { eyeSquintRight: 1.0 }, side: 'right' },
      { name: 'browDownLeft', weights: { browDownLeft: 1.0 }, side: 'left' },
    ];
    const asymStats = {};
    let minAsymRatio = 999.0;
    for (const ac of asymCases) {
      await page.evaluate((w) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setMorphWeights(w);
        if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
      }, ac.weights);
      const skinM = await captureSkinMeshId(page, resolve(A06_OUT_DIR, `asym_${ac.name}_meshid.png`));

      await page.evaluate(() => window.__moppetStudio.setDebugMode('normals'));
      await setSkinWrinkleEnabled(page, true);
      const nOn = resolve(A06_OUT_DIR, `asym_${ac.name}_normals_on.png`);
      await page.screenshot({ path: nOn });

      await setSkinWrinkleEnabled(page, false);
      const nOff = resolve(A06_OUT_DIR, `asym_${ac.name}_normals_off.png`);
      await page.screenshot({ path: nOff });

      const diffPng = resolve(A06_OUT_DIR, `asym_${ac.name}_normals_diff.png`);
      const st = measureSkinNormalDeltaAndAsymmetry({
        imgOnPath: nOn,
        imgOffPath: nOff,
        meshIdPngPath: skinM.maskPng,
        diffOutPath: diffPng,
        expectedSide: ac.side,
      });
      asymStats[ac.name] = st;
      minAsymRatio = Math.min(minAsymRatio, st.asymmetry_ratio);
    }

    // Studio asymmetric beauty + 3-DOF neck tilt/pitch/yaw + timed speech renders (full directed-lighting post ON)
    await page.evaluate(() => {
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(true);
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.applyMorphAndRigExpression('asymmetric');
    });
    await setSkinWrinkleEnabled(page, true);
    const asymLitPng = resolve(A06_OUT_DIR, 'expr_asymmetric_lit.png');
    await page.screenshot({ path: asymLitPng });

    await page.evaluate(() => {
      window.__moppetStudio.setCameraPreset('front');
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setNeckYaw(22);
      window.__moppetStudio.setNeckPitch(-14);
      window.__moppetStudio.setNeckTilt(12);
    });
    await settleFrames(page, 6);
    const neckPng = resolve(A06_OUT_DIR, 'neck_3dof_yaw22_pitch-14_tilt12.png');
    await page.screenshot({ path: neckPng });
    const neckTelemetry = await page.evaluate(() => window.__moppetStudio.getDeformationTelemetry());

    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setCameraPreset('front');
    });
    const speechTimes = [0.35, 0.80, 1.25, 2.65];
    const speechPngs = {};
    for (const ts of speechTimes) {
      await page.evaluate((t) => window.__moppetStudio.sampleTimedSpeech(t), ts);
      await settleFrames(page, 5);
      const p = resolve(A06_OUT_DIR, `timed_speech_t${String(ts).replace('.', 'p')}.png`);
      await page.screenshot({ path: p });
      speechPngs[String(ts)] = p;
    }

    const reportPath = resolve(A06_OUT_DIR, 'a06_dynamic_skin_report.json');
    const report = {
      schema: 'moppet.v4.a06_dynamic_skin_report/1',
      generated_at: new Date().toISOString(),
      staged_branch: 'v4-a06-dynamic-skin',
      runtime_branch: 'v4-a00-runtime',
      a06_glb: A06_GLB,
      neutral_lab_de_max: round6(worstNeutralDe),
      neutral_lab_de_by_light: neutralByLight,
      neutral_leaked_negative_control: negLeakStats,
      min_expression_normal_delta_deg: round6(minNormalDeltaDeg),
      expression_normal_deltas: exprNormalStats,
      min_asymmetry_ratio: round6(minAsymRatio),
      asymmetry_cases: asymStats,
      neck_3dof_telemetry: neckTelemetry,
      timed_speech_pngs: speechPngs,
      page_errors: errors,
    };
    writeJson(reportPath, report);

    const keyArtifacts = [
      reportPath,
      resolve(A06_OUT_DIR, 'expr_frown_lit.png'),
      resolve(A06_OUT_DIR, 'expr_brow_raise_lit.png'),
      resolve(A06_OUT_DIR, 'expr_smile_lit.png'),
      resolve(A06_OUT_DIR, 'expr_frown_normals_diff.png'),
      resolve(A06_OUT_DIR, 'asym_mouthSmileLeft_normals_diff.png'),
      asymLitPng,
      neckPng,
    ];

    const evNeutral = emitCheckedEvidenceRecord({
      outPath: resolve(EVIDENCE_A06_DIR, 'A06.wrinkle.neutral_lab_de.json'),
      criterionId: 'A06.wrinkle.neutral_lab_de',
      subjectPath: A06_GLB,
      subjectAsset: 'd00_ni_v2_a06_staged',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: round6(worstNeutralDe),
      n: lights.length,
      artifacts: keyArtifacts,
      notes: `Max CIE76 Lab ΔE on eroded skin pixels across 5 canonical lighting rigs (deterministic direct WebGPU, ON vs OFF at neutral pose)=${round6(worstNeutralDe)}; deliberate leaked-neutral negative control max=${negLeakStats.max_lab_de} (p95=${negLeakStats.p95_lab_de}).`,
    });
    const evNormal = emitCheckedEvidenceRecord({
      outPath: resolve(EVIDENCE_A06_DIR, 'A06.wrinkle.normal_delta_deg.json'),
      criterionId: 'A06.wrinkle.normal_delta_deg',
      subjectPath: A06_GLB,
      subjectAsset: 'd00_ni_v2_a06_staged',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: round6(minNormalDeltaDeg),
      n: exprSpecs.length,
      artifacts: keyArtifacts,
      notes: `Min active-region mean shading-normal angular delta on pure skin pixels across brow_raise/frown/squint/smile (same posed geometry, ON vs OFF)=${round6(minNormalDeltaDeg)} deg.`,
    });
    const evAsym = emitCheckedEvidenceRecord({
      outPath: resolve(EVIDENCE_A06_DIR, 'A06.wrinkle.asymmetry_ratio.json'),
      criterionId: 'A06.wrinkle.asymmetry_ratio',
      subjectPath: A06_GLB,
      subjectAsset: 'd00_ni_v2_a06_staged',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: round6(minAsymRatio),
      n: asymCases.length,
      artifacts: keyArtifacts,
      notes: `Min activated/opposite skin-hemisphere normal-delta energy ratio across mouthSmileLeft, browOuterUpLeft, eyeSquintRight, browDownLeft=${round6(minAsymRatio)}.`,
    });

    console.log(JSON.stringify({
      neutral_lab_de_max: round6(worstNeutralDe),
      neg_control_leaked_max_de: negLeakStats.max_lab_de,
      min_expression_normal_delta_deg: round6(minNormalDeltaDeg),
      per_expr_mean_core_deg: Object.fromEntries(Object.entries(exprNormalStats).map(([k, v]) => [k, v.mean_core_deg])),
      per_expr_mean_region_deg: Object.fromEntries(Object.entries(exprNormalStats).map(([k, v]) => [k, v.mean_region_deg])),
      per_expr_p90_region_deg: Object.fromEntries(Object.entries(exprNormalStats).map(([k, v]) => [k, v.p90_region_deg])),
      min_asymmetry_ratio: round6(minAsymRatio),
      per_asym_ratio: Object.fromEntries(Object.entries(asymStats).map(([k, v]) => [k, v.asymmetry_ratio])),
      evidence: {
        neutral_lab_de: evNeutral.outcome,
        normal_delta_deg: evNormal.outcome,
        asymmetry_ratio: evAsym.outcome,
      },
      page_errors: errors.length,
    }, null, 2));

    if (
      worstNeutralDe > 0.5
      || negLeakStats.max_lab_de <= 0.5
      || minNormalDeltaDeg < 2.5
      || minAsymRatio < 3.0
      || errors.length > 0
    ) {
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}

function round6(v) {
  return Number(Number(v).toFixed(6));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
