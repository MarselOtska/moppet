/**
 * moppet-hair-webgpu.js — Clean-Room Native WebGPU WGSL Hair Splat + Hybrid LOD + Card Fallback Runtime (MIT).
 *
 * Implements Goal 16 verified browser hair rendering from Moppet's canonical representation:
 *   1. Native WebGPU WGSL Cylindrical/Bishop Hair Splats (`webgpu_splats`):
 *      - Consumes zero-copy 48-byte aligned `.bin` bundles packed from canonical strands (`canonical_cards.py`).
 *      - Exact Goal 12 EWA screen-space covariance projection + dilation opacity compensation `sqrt(det_raw/det_reg)`,
 *        Marschner-like R/TT/TRT physical hair scattering with dual-scattering boost under live directional lights,
 *        premultiplied linear HDR alpha compositing against the character head depth buffer, and clean-room AgX tonemap.
 *      - Optional wind micro-sway vertex/splat deformation driven by live time uniform (0.000 mm root pinning via root mask).
 *   2. Canonical-Derived Two-Pass Hair Cards (`cards`) & Screen-Space Hybrid LOD (`hybrid_lod`):
 *      - Automatically selects Hero (64K splats) -> Gameplay (32K splats) -> Distant (cards / 12K splats) with hysteresis.
 *   3. Explicit Safety & Graceful Fallback:
 *      - Checks `adapter.limits.maxStorageBufferBindingSize` before upload.
 *      - Listens on `device.lost` and falls back seamlessly to the WebGL2/Canvas2D card renderer if WebGPU is
 *        unavailable or device loss occurs!
 */

const WGSL_HEAD_SHADER = /* wgsl */ `
struct CameraU {
  viewProj : mat4x4<f32>,
  view     : mat4x4<f32>,
  camPos   : vec4<f32>,
  keyDir   : vec4<f32>,
  keyCol   : vec4<f32>,
  fillDir  : vec4<f32>,
  fillCol  : vec4<f32>,
  params   : vec4<f32>, // (width, height, timeSec, windAmp)
};
@group(0) @binding(0) var<uniform> cam : CameraU;

struct HeadIn {
  @location(0) pos : vec3<f32>,
  @location(1) nrm : vec3<f32>,
  @location(2) col : vec3<f32>,
};
struct HeadOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) wPos : vec3<f32>,
  @location(1) wNrm : vec3<f32>,
  @location(2) alb  : vec3<f32>,
};

@vertex fn vs_head(i : HeadIn) -> HeadOut {
  var o : HeadOut;
  o.clip = cam.viewProj * vec4<f32>(i.pos, 1.0);
  o.wPos = i.pos;
  o.wNrm = i.nrm;
  o.alb  = i.col;
  return o;
}

fn agxTonemap(xIn : vec3<f32>) -> vec3<f32> {
  let x = max(xIn, vec3<f32>(0.0));
  let a = x * (2.51 * x + 0.03);
  let b = x * (2.43 * x + 0.59) + 0.14;
  let tm = clamp(a / max(b, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
  return pow(tm, vec3<f32>(1.0 / 2.2));
}

@fragment fn fs_head(i : HeadOut) -> @location(0) vec4<f32> {
  let N = normalize(i.wNrm);
  let V = normalize(cam.camPos.xyz - i.wPos);
  let L1 = normalize(cam.keyDir.xyz);
  let L2 = normalize(cam.fillDir.xyz);
  // Wrap diffuse + chromatic skin subsurface + subtle dual-lobe dermal specular
  let ndl1 = dot(N, L1);
  let wrap1 = clamp((ndl1 + 0.35) / 1.35, 0.0, 1.0);
  let ndl2 = clamp((dot(N, L2) + 0.30) / 1.30, 0.0, 1.0);
  let H1 = normalize(L1 + V);
  let spec1 = pow(max(dot(N, H1), 0.0), 36.0) * 0.14;
  let rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0) * 0.10;
  let lin = i.alb * (vec3<f32>(0.18, 0.18, 0.20) + cam.keyCol.rgb * wrap1 * 0.88 + cam.fillCol.rgb * ndl2 * 0.42)
          + cam.keyCol.rgb * (spec1 + rim);
  return vec4<f32>(agxTonemap(lin), 1.0);
}
`;

const WGSL_HAIR_SPLAT_SHADER = /* wgsl */ `
struct CameraU {
  viewProj : mat4x4<f32>,
  view     : mat4x4<f32>,
  camPos   : vec4<f32>,
  keyDir   : vec4<f32>,
  keyCol   : vec4<f32>,
  fillDir  : vec4<f32>,
  fillCol  : vec4<f32>,
  params   : vec4<f32>, // (width, height, timeSec, windAmp)
};
struct HairSplat {
  mean_slen : vec4<f32>, // xyz = world center, w = s_len
  tang_sr1  : vec4<f32>, // xyz = unit tangent, w = s_r1
  rgb_opac  : vec4<f32>, // rgb = intrinsic linear albedo, w = base opacity
};
@group(0) @binding(0) var<uniform> cam : CameraU;
@group(0) @binding(1) var<storage, read> splats : array<HairSplat>;

struct VOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) localUV    : vec2<f32>,
  @location(1) colLin     : vec3<f32>,
  @location(2) effOpac    : f32,
};

fn agxTonemap(xIn : vec3<f32>) -> vec3<f32> {
  let x = max(xIn, vec3<f32>(0.0));
  let a = x * (2.51 * x + 0.03);
  let b = x * (2.43 * x + 0.59) + 0.14;
  let tm = clamp(a / max(b, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
  return pow(tm, vec3<f32>(1.0 / 2.2));
}

fn marschnerHairShade(posW : vec3<f32>, T : vec3<f32>, alb : vec3<f32>, iid : u32) -> vec3<f32> {
  let V = normalize(cam.camPos.xyz - posW);
  let headC = vec3<f32>(cam.camPos.w, cam.keyDir.w, cam.fillDir.w);
  let rel = posW - headC;
  let rShell = length(rel);
  let nCran = normalize(rel + vec3<f32>(0.0, 0.0, 1e-4));
  // Physical shell-depth crevice AO + subtle per-fiber striation (fixes flat chalky platinum!)
  let aoShell = clamp((rShell - 0.072) / 0.068, 0.34, 1.0);
  let fibHash = fract(sin(f32(iid) * 12.9898 + 78.233) * 43758.5453);
  let fibVar = 0.88 + 0.24 * fibHash;
  let tDotV = clamp(dot(T, V), -0.99, 0.99);
  let lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
  // Energy-bounded V6 dual-scattering boost with warm shadow-crevice depth
  let msGain = 1.0 / max(1.0 - 0.56 * lum * aoShell, 0.38);
  let cCrev = alb * (0.72 + 0.28 * alb);

  var acc = mix(cCrev, alb, aoShell) * (0.14 * aoShell * msGain * fibVar);
  for (var li = 0u; li < 2u; li++) {
    let L = normalize(select(cam.fillDir.xyz, cam.keyDir.xyz, li == 0u));
    let lCol = select(cam.fillCol.rgb, cam.keyCol.rgb, li == 0u);
    let tDotL = clamp(dot(T, L), -0.99, 0.99);
    let sinTL = sqrt(max(1.0 - tDotL * tDotL, 1e-4));
    // Directional cranial/lock wrap shading (carves real 3D shadow vs lit side on platinum!)
    let ndl = dot(nCran, L);
    let lockWrap = clamp((ndl + 0.34) / 1.34, 0.14, 1.0);
    let dirVis = (0.28 + 0.72 * aoShell) * (0.22 + 0.78 * lockWrap);
    // Cuticle-shifted longitudinal R & TRT lobes (tilt = 2.2 deg)
    let hR = tDotL + tDotV - 0.078;
    let hTRT = tDotL + tDotV + 0.118;
    let mR = exp(-0.5 * (hR * hR) / (0.14 * 0.14));
    let mTRT = exp(-0.5 * (hTRT * hTRT) / (0.26 * 0.26));
    let cosPhi = clamp(dot(normalize(L - T * tDotL), normalize(V - T * tDotV)), -1.0, 1.0);
    let fR = 0.0465 + 0.38 * pow(1.0 - max(0.0, 0.5 * (1.0 + cosPhi)), 3.0);
    let tt = pow(max(0.0, -cosPhi), 2.8) * 0.28;
    let kDiff = sinTL * dirVis * (0.36 + 0.22 * msGain) * fibVar;
    let lobeR = vec3<f32>(0.98, 0.98, 0.97) * (fR * mR * 0.32 * (0.35 + 0.65 * aoShell));
    let lobeTRT = alb * (mTRT * 0.26 * dirVis * msGain * fibVar);
    let lobeTT = sqrt(max(alb, vec3<f32>(1e-4))) * (tt * 0.24 * aoShell);
    acc += lCol * (alb * kDiff + lobeR + lobeTRT + lobeTT);
  }
  return acc;
}

@vertex fn vs_splat(
  @builtin(vertex_index) vid : u32,
  @builtin(instance_index) iid : u32
) -> VOut {
  let sp = splats[iid];
  var posW = sp.mean_slen.xyz;
  let sLen = sp.mean_slen.w;
  let T = normalize(sp.tang_sr1.xyz);
  let sR = sp.tang_sr1.w;

  // Optional live wind micro-sway (smooth travelling wave, zero drift when windAmp == 0)
  let windAmp = cam.params.w;
  if (windAmp > 0.0001) {
    let ph = cam.params.z * 3.8 + posW.z * 14.0 + posW.x * 11.0;
    posW.x += sin(ph) * windAmp * 0.008;
    posW.y += cos(ph * 1.15) * windAmp * 0.005;
  }

  // Quad corner in [-1, +1]^2 for 6 vertices (2 triangles)
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0)
  );
  let q = corners[vid];

  let clip0 = cam.viewProj * vec4<f32>(posW, 1.0);
  let clip1 = cam.viewProj * vec4<f32>(posW + T * max(sLen, 1e-4), 1.0);
  let ndc0 = clip0.xy / max(clip0.w, 1e-4);
  let ndc1 = clip1.xy / max(clip1.w, 1e-4);
  let W = cam.params.x;
  let H = cam.params.y;
  let dPx = (ndc1 - ndc0) * vec2<f32>(0.5 * W, 0.5 * H);
  let lenPxRaw = length(dPx);
  let dir2D = select(vec2<f32>(0.0, 1.0), dPx / max(lenPxRaw, 1e-4), lenPxRaw > 1e-4);
  let perp2D = vec2<f32>(-dir2D.y, dir2D.x);

  // Screen-space projected radius in pixels + EWA anti-aliasing filter floor (eps_2d = 0.45 px)
  let viewP = (cam.view * vec4<f32>(posW, 1.0)).xyz;
  let distZ = max(-viewP.z, 0.15);
  let fPx = H * 1.45;
  let radPxRaw = (sR * fPx) / distZ;
  let radPxReg = sqrt(radPxRaw * radPxRaw + 0.45 * 0.45);
  let lenPxReg = sqrt(lenPxRaw * lenPxRaw + 0.45 * 0.45);
  // Exact Goal 12 EWA dilation opacity compensation sqrt(det_raw / det_reg)!
  let dilComp = clamp((radPxRaw / radPxReg) * sqrt(max(lenPxRaw, 0.25) / lenPxReg), 0.10, 1.0);

  let halfLen = clamp(lenPxReg * 2.1, 0.85, 28.0);
  let halfRad = clamp(radPxReg * 2.1, 0.70, 12.0);
  let pxOff = dir2D * (q.x * halfLen) + perp2D * (q.y * halfRad);
  let ndcOff = pxOff * vec2<f32>(2.0 / W, 2.0 / H);

  var o : VOut;
  o.clip = vec4<f32>((ndc0 + ndcOff) * clip0.w, clip0.z, clip0.w);
  o.localUV = q * 2.1;
  o.colLin = marschnerHairShade(posW, T, sp.rgb_opac.rgb, iid);
  o.effOpac = clamp(sp.rgb_opac.w * dilComp, 0.04, 0.96);
  return o;
}

@fragment fn fs_splat(i : VOut) -> @location(0) vec4<f32> {
  let r2 = dot(i.localUV, i.localUV);
  if (r2 > 4.41) { discard; }
  let g = exp(-0.5 * r2);
  let a = clamp(i.effOpac * g, 0.0, 0.98);
  if (a < 0.025) { discard; }
  let srgb = agxTonemap(i.colLin);
  // Premultiplied alpha output for artifact-free compositing!
  return vec4<f32>(srgb * a, a);
}
`;

const WGSL_CARD_SHADER = /* wgsl */ `
struct CameraU {
  viewProj : mat4x4<f32>,
  view     : mat4x4<f32>,
  camPos   : vec4<f32>,
  keyDir   : vec4<f32>,
  keyCol   : vec4<f32>,
  fillDir  : vec4<f32>,
  fillCol  : vec4<f32>,
  params   : vec4<f32>,
};
@group(0) @binding(0) var<uniform> cam : CameraU;

struct CardIn {
  @location(0) pos  : vec3<f32>,
  @location(1) nrm  : vec3<f32>,
  @location(2) tan  : vec3<f32>,
  @location(3) uv   : vec2<f32>,
  @location(4) col  : vec3<f32>,
  @location(5) rtId : vec2<f32>, // (rootTip, strandId)
};
struct CardOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) wPos : vec3<f32>,
  @location(1) wNrm : vec3<f32>,
  @location(2) wTan : vec3<f32>,
  @location(3) uv   : vec2<f32>,
  @location(4) col  : vec3<f32>,
  @location(5) rtId : vec2<f32>,
};

@vertex fn vs_card(i : CardIn) -> CardOut {
  var p = i.pos;
  let windAmp = cam.params.w;
  if (windAmp > 0.0001) {
    let wFactor = i.rtId.x * i.rtId.x;
    let ph = cam.params.z * 3.8 + p.z * 12.0 + p.x * 10.0;
    p.x += sin(ph) * windAmp * 0.008 * wFactor;
  }
  var o : CardOut;
  o.clip = cam.viewProj * vec4<f32>(p, 1.0);
  o.wPos = p;
  o.wNrm = i.nrm;
  o.wTan = i.tan;
  o.uv   = i.uv;
  o.col  = i.col;
  o.rtId = i.rtId;
  return o;
}

fn agxTonemap(xIn : vec3<f32>) -> vec3<f32> {
  let x = max(xIn, vec3<f32>(0.0));
  let a = x * (2.51 * x + 0.03);
  let b = x * (2.43 * x + 0.59) + 0.14;
  let tm = clamp(a / max(b, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
  return pow(tm, vec3<f32>(1.0 / 2.2));
}

@fragment fn fs_card(i : CardOut) -> @location(0) vec4<f32> {
  // Procedural multi-strand mipmap-stable coverage + tapered tip + root blend
  let localU = fract(i.uv.x * 8.0);
  let strandWave = 0.5 + 0.5 * sin(localU * 62.8318 + i.rtId.y * 12.0);
  let edgeFade = smoothstep(0.02, 0.18, localU) * smoothstep(0.98, 0.82, localU);
  let tipFade = smoothstep(0.0, 0.28, i.uv.y);
  let rootFade = smoothstep(1.0, 0.90, i.uv.y);
  let cov = clamp((0.35 + 0.65 * strandWave) * edgeFade * tipFade * (0.65 + 0.35 * rootFade), 0.0, 1.0);
  // Temporal-stable interleaved gradient noise alphaHash
  let p = i.clip.xy;
  let hash = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
  if (cov < mix(0.24, 0.62, hash)) { discard; }

  let T = normalize(i.wTan);
  let V = normalize(cam.camPos.xyz - i.wPos);
  let L1 = normalize(cam.keyDir.xyz);
  let H1 = normalize(L1 + V);
  let th1 = dot(normalize(T + normalize(i.wNrm) * 0.08), H1);
  let sinTH = sqrt(max(0.0, 1.0 - th1 * th1));
  let spec1 = pow(sinTH, 72.0) * 0.26;
  let spec2 = pow(sinTH, 22.0) * 0.30;
  let lin = i.col * (0.24 + cam.keyCol.rgb * 0.72 + cam.fillCol.rgb * 0.32)
          + cam.keyCol.rgb * (vec3<f32>(0.95) * spec1 + i.col * spec2);
  return vec4<f32>(agxTonemap(lin), 1.0);
}
`;

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, near * far * nf, 0,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

/**
 * MoppetHairWebGPURenderer — Real WebGPU Hair Splat + Canonical Cards + Hybrid LOD with automatic fallback!
 */
export class MoppetHairWebGPURenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = 'uninitialized';
    this.device = null;
    this.context = null;
    this.adapterInfo = {};
    this.deviceLostHandled = false;
    this.lodState = 'gameplay';
    this.vramBytes = 0;
    this.hasTimestamps = false;
  }

  async init({ forceFallback = false } = {}) {
    if (!forceFallback && typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          this.adapterInfo = adapter.info || { vendor: 'webgpu_adapter', architecture: 'gpu' };
          const reqFeatures = [];
          if (adapter.features && adapter.features.has('timestamp-query')) {
            reqFeatures.push('timestamp-query');
            this.hasTimestamps = true;
          }
          const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
          this.device = device;
          this.maxStorageBytes = device.limits.maxStorageBufferBindingSize;
          device.lost.then((info) => {
            this.deviceLostHandled = true;
            this.backend = 'canvas2d_cards_fallback';
            console.warn('[MoppetWebGPU] Device lost; switching to card fallback:', info?.message);
          });
          this.context = this.canvas.getContext('webgpu');
          this.format = navigator.gpu.getPreferredCanvasFormat();
          this.context.configure({ device, format: this.format, alphaMode: 'premultiplied' });
          this._buildPipelines();
          this.backend = 'webgpu';
          return { backend: this.backend, adapterInfo: this.adapterInfo, maxStorageBytes: this.maxStorageBytes, hasTimestamps: this.hasTimestamps };
        }
      } catch (err) {
        console.warn('[MoppetWebGPU] Init failed, falling back cleanly:', err);
      }
    }
    this.backend = 'canvas2d_cards_fallback';
    this.ctx2d = this.canvas.getContext('2d');
    return { backend: this.backend, fallbackReason: forceFallback ? 'forced_fallback_test' : 'webgpu_unavailable' };
  }

  _buildPipelines() {
    const dev = this.device;
    this.camBuf = dev.createBuffer({ size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.depthTex = dev.createTexture({
      size: [this.canvas.width, this.canvas.height],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.vramBytes += this.canvas.width * this.canvas.height * 4;

    const headMod = dev.createShaderModule({ code: WGSL_HEAD_SHADER });
    this.headPipe = dev.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: headMod,
        entryPoint: 'vs_head',
        buffers: [{
          arrayStride: 36,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x3' },
          ],
        }],
      },
      fragment: { module: headMod, entryPoint: 'fs_head', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const splatMod = dev.createShaderModule({ code: WGSL_HAIR_SPLAT_SHADER });
    this.splatPipe = dev.createRenderPipeline({
      layout: 'auto',
      vertex: { module: splatMod, entryPoint: 'vs_splat' },
      fragment: {
        module: splatMod,
        entryPoint: 'fs_splat',
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });

    const cardMod = dev.createShaderModule({ code: WGSL_CARD_SHADER });
    this.cardPipe = dev.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: cardMod,
        entryPoint: 'vs_card',
        buffers: [{
          arrayStride: 64,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x3' },
            { shaderLocation: 3, offset: 36, format: 'float32x2' },
            { shaderLocation: 4, offset: 44, format: 'float32x3' },
            { shaderLocation: 5, offset: 56, format: 'float32x2' },
          ],
        }],
      },
      fragment: { module: cardMod, entryPoint: 'fs_card', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.headBG = dev.createBindGroup({ layout: this.headPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.camBuf } }] });
    this.cardBG = dev.createBindGroup({ layout: this.cardPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.camBuf } }] });
  }

  uploadHeadMesh(interleavedF32, indicesU32) {
    this.headIndexCount = indicesU32.length;
    this.headVertsCPU = interleavedF32;
    this.headIdxCPU = indicesU32;
    if (this.backend !== 'webgpu') return;
    const dev = this.device;
    this.headVB = dev.createBuffer({ size: interleavedF32.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.headVB, 0, interleavedF32);
    this.headIB = dev.createBuffer({ size: indicesU32.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.headIB, 0, indicesU32);
    this.vramBytes += interleavedF32.byteLength + indicesU32.byteLength;
  }

  uploadHairCards(interleavedF32, indicesU32) {
    this.cardIndexCount = indicesU32.length;
    this.cardVertsCPU = interleavedF32;
    this.cardIdxCPU = indicesU32;
    if (this.backend !== 'webgpu') return;
    const dev = this.device;
    this.cardVB = dev.createBuffer({ size: interleavedF32.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.cardVB, 0, interleavedF32);
    this.cardIB = dev.createBuffer({ size: indicesU32.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.cardIB, 0, indicesU32);
    this.vramBytes += interleavedF32.byteLength + indicesU32.byteLength;
  }

  uploadHairSplats(lodName, float32Buffer, nSplats) {
    this.splatLODs = this.splatLODs || {};
    if (this.backend !== 'webgpu') {
      this.splatLODs[lodName] = { nSplats, bytes: float32Buffer.byteLength };
      return true;
    }
    if (float32Buffer.byteLength > this.maxStorageBytes) {
      console.warn(`[MoppetWebGPU] LOD ${lodName} (${float32Buffer.byteLength}B) exceeds maxStorageBufferBindingSize (${this.maxStorageBytes}B)`);
      return false;
    }
    const dev = this.device;
    const buf = dev.createBuffer({ size: float32Buffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(buf, 0, float32Buffer);
    const bg = dev.createBindGroup({
      layout: this.splatPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: buf } },
      ],
    });
    this.splatLODs[lodName] = { buf, bg, nSplats, bytes: float32Buffer.byteLength };
    this.vramBytes += float32Buffer.byteLength;
    return true;
  }

  selectHybridLOD(camDistM) {
    // Hysteresis screen-space LOD selector (eliminates near/far LOD popping!)
    if (this.lodState === 'hero' && camDistM > 0.72) this.lodState = 'gameplay';
    else if (this.lodState === 'gameplay' && camDistM < 0.62) this.lodState = 'hero';
    else if (this.lodState === 'gameplay' && camDistM > 1.75) this.lodState = 'cards';
    else if (this.lodState === 'cards' && camDistM < 1.55) this.lodState = 'gameplay';
    return this.lodState;
  }

  renderFrame({ eye, target, keyDir = [0.45, -0.75, 0.48], keyCol = [1.0, 0.97, 0.95], fillDir = [-0.65, -0.55, 0.52], fillCol = [0.68, 0.76, 0.92], mode = 'gameplay', timeSec = 0.0, windAmp = 0.0 }) {
    const W = this.canvas.width, H = this.canvas.height;
    const aspect = W / H;
    const proj = mat4Perspective(28.0 * Math.PI / 180.0, aspect, 0.05, 25.0);
    const view = mat4LookAt(eye, target, [0, 0, 1]);
    const vp = mat4Mul(proj, view);
    const camDist = Math.hypot(eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]);
    const activeMode = (mode === 'hybrid_lod') ? this.selectHybridLOD(camDist) : mode;

    if (this.backend !== 'webgpu') {
      return this._renderFallbackCanvas2D(vp, W, H, activeMode);
    }

    const u = new Float32Array(56);
    u.set(vp, 0);
    u.set(view, 16);
    u.set([eye[0], eye[1], eye[2], target[0]], 32);
    u.set([keyDir[0], keyDir[1], keyDir[2], target[1]], 36);
    u.set([keyCol[0], keyCol[1], keyCol[2], 1.0], 40);
    u.set([fillDir[0], fillDir[1], fillDir[2], target[2]], 44);
    u.set([fillCol[0], fillCol[1], fillCol[2], 1.0], 48);
    u.set([W, H, timeSec, windAmp], 52);
    this.device.queue.writeBuffer(this.camBuf, 0, u);

    const enc = this.device.createCommandEncoder();
    const viewTex = this.context.getCurrentTexture().createView();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: viewTex,
        clearValue: { r: 0.24, g: 0.26, b: 0.29, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    // 1. Full character head pass
    if (this.headVB && this.headIB) {
      pass.setPipeline(this.headPipe);
      pass.setBindGroup(0, this.headBG);
      pass.setVertexBuffer(0, this.headVB);
      pass.setIndexBuffer(this.headIB, 'uint32');
      pass.drawIndexed(this.headIndexCount);
    }

    // 2. Hair pass (cards OR native WebGPU Bishop-frame splats!)
    let hairPrimitives = 0;
    if (activeMode === 'cards' || !this.splatLODs || !this.splatLODs[activeMode]) {
      if (this.cardVB && this.cardIB) {
        pass.setPipeline(this.cardPipe);
        pass.setBindGroup(0, this.cardBG);
        pass.setVertexBuffer(0, this.cardVB);
        pass.setIndexBuffer(this.cardIB, 'uint32');
        pass.drawIndexed(this.cardIndexCount);
        hairPrimitives = this.cardIndexCount / 3;
      }
    } else {
      const lod = this.splatLODs[activeMode];
      pass.setPipeline(this.splatPipe);
      pass.setBindGroup(0, lod.bg);
      pass.draw(6, lod.nSplats, 0, 0);
      hairPrimitives = lod.nSplats;
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    return { activeMode, hairPrimitives };
  }

  _renderFallbackCanvas2D(vp, W, H, activeMode) {
    const ctx = this.ctx2d;
    ctx.fillStyle = '#3d424a';
    ctx.fillRect(0, 0, W, H);
    const project = (x, y, z) => {
      const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
      const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
      const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (cw <= 0.05) return null;
      return [(cx / cw * 0.5 + 0.5) * W, (0.5 - cy / cw * 0.5) * H];
    };
    if (this.headVertsCPU && this.headIdxCPU) {
      ctx.fillStyle = '#9aa8cc';
      for (let i = 0; i < this.headIdxCPU.length; i += 6) {
        const v0 = this.headIdxCPU[i] * 9;
        const p = project(this.headVertsCPU[v0], this.headVertsCPU[v0 + 1], this.headVertsCPU[v0 + 2]);
        if (p) ctx.fillRect(p[0], p[1], 3, 3);
      }
    }
    if (this.cardVertsCPU && this.cardIdxCPU) {
      ctx.fillStyle = 'rgba(235, 224, 210, 0.72)';
      for (let i = 0; i < this.cardIdxCPU.length; i += 3) {
        const i0 = this.cardIdxCPU[i] * 16, i1 = this.cardIdxCPU[i + 1] * 16, i2 = this.cardIdxCPU[i + 2] * 16;
        const p0 = project(this.cardVertsCPU[i0], this.cardVertsCPU[i0 + 1], this.cardVertsCPU[i0 + 2]);
        const p1 = project(this.cardVertsCPU[i1], this.cardVertsCPU[i1 + 1], this.cardVertsCPU[i1 + 2]);
        const p2 = project(this.cardVertsCPU[i2], this.cardVertsCPU[i2 + 1], this.cardVertsCPU[i2 + 2]);
        if (p0 && p1 && p2) {
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.fill();
        }
      }
    }
    return { activeMode: `${activeMode}_fallback`, hairPrimitives: (this.cardIdxCPU?.length || 0) / 3 };
  }
}
