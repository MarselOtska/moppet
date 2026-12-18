/**
 * moppet-materials-webgpu.js — Three.js r187 WebGPU TSL Digital Human Shader Suite.
 *
 * Compatible with `three/webgpu`, `three/tsl`, and `directed-lighting` (<=16 samplers/stage):
 *   - skin:          Dual-lobe specular (dermal + zone-modulated oil clearcoat), physically motivated
 *                    chromatic RGB subsurface scattering + backlit tissue transmission (Barré-Brisebois/Bouchard
 *                    driven by active key/sun light vector & thickness map — zero fake constant emissive!),
 *                    mip-aware distance-faded RNM micro-pore normal + live 3-region FACS/ARKit dynamic
 *                    expression wrinkle normal perturbation & compression flush, cavity AO, and peach-fuzz sheen.
 *   - cornea:        Glossy physical corneal dome (IOR 1.376, clearcoat 1.0, Fresnel catchlights, zero milky veil)
 *   - iris:          Corneal-refraction parallax-recessed iris/sclera with live pupil dilation & limbal depth
 *   - eye_occlusion: Soft upper-lid & eye-corner contact shadow (MultiplyBlending, premultipliedAlpha)
 *   - tearline:      Wet Fresnel specular meniscus (IOR 1.336, clearcoat 1.0)
 *   - teeth / oral:  Enamel wet clearcoat + mucosal subsurface warmth for gums & tongue
 *   - eyelash/brow:  Dithered/alpha-tested double-sided cards with directional anisotropic highlight
 *   - vellus:        Subtle directional facial peach-fuzz sheen
 */

import * as THREE from 'three/webgpu';
import {
  Fn,
  uniform,
  uv,
  texture,
  vec2,
  vec3,
  vec4,
  float,
  mix,
  smoothstep,
  clamp,
  max,
  min,
  dot,
  normalize,
  sqrt,
  select,
  pow,
  length,
  positionView,
  positionWorld,
  normalWorld,
  cameraPosition,
  normalMap,
} from 'three/tsl';

async function loadEmbeddedAuxTexture(parser, texIdx, isSRGB) {
  if (!parser || typeof texIdx !== 'number') return null;
  try {
    const tex = await parser.getDependency('texture', texIdx);
    if (tex) {
      tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.needsUpdate = true;
    }
    return tex;
  } catch {
    return null;
  }
}

function toLinearColor(arr, fallback) {
  const c = Array.isArray(arr) && arr.length >= 3 ? arr : fallback;
  return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
}

/** Reoriented Normal Mapping (RNM) in tangent space (unit vectors in [-1, 1]). */
const rnmBlendTS = Fn(([baseN, detailN, weight]) => {
  const d = mix(vec3(0.0, 0.0, 1.0), detailN, clamp(weight, 0.0, 1.0));
  const t = vec3(baseN.xy, baseN.z.add(1.0));
  const u = vec3(d.xy.negate(), d.z);
  const r = t.mul(dot(t, u)).sub(u.mul(t.z));
  const len2 = dot(r, r);
  return select(len2.greaterThan(1e-8), r.div(sqrt(len2)), baseN);
});

/**
 * Build multilayer physically based WebGPU TSL skin material.
 * R03/R08 Sampler budget: albedo + normal + roughness + pbr_packed (R=thickness, G=cavity_ao, B=zone_rough, A=zone_sss)
 * + micro_normal + wrinkle_mask + wrinkle_normal = 7 material textures (<=10/16 total samplers -> zero budget warn!).
 */
export function buildSkinNodeMaterial(orig, cfg, aux, lightingUniforms) {
  const uSssStrength = uniform(cfg.sss_strength ?? 0.34);
  const sssCol = toLinearColor(cfg.sss_falloff_rgb || cfg.sss_tint, [0.92, 0.34, 0.20]);
  const uSssFalloff = uniform(sssCol);
  const uMicroTile = uniform(cfg.micro_normal_tile ?? 28.0);
  const uMicroScale = uniform(Math.min(cfg.micro_normal_scale ?? 0.16, 0.22));
  const uCavityStrength = uniform(Math.min(cfg.cavity_ao_strength ?? 0.42, 0.50));
  const uOilStrength = uniform(Math.min(cfg.oil_specular_strength ?? 0.08, 0.11));
  const uOilRoughness = uniform(Math.max(cfg.oil_specular_roughness ?? 0.44, 0.42));
  const uWrinkleWeights = uniform(
    Array.isArray(cfg.wrinkle_weights) && cfg.wrinkle_weights.length >= 3
      ? new THREE.Vector3(cfg.wrinkle_weights[0], cfg.wrinkle_weights[1], cfg.wrinkle_weights[2])
      : new THREE.Vector3(0.0, 0.0, 0.0)
  );
  const uWrinkleNormalStrength = uniform(cfg.wrinkle_strength ?? 0.58);
  const uWrinkleFlowTint = uniform(toLinearColor(cfg.wrinkle_flow_tint, [0.92, 0.38, 0.34]));
  const uWrinkleFlowStrength = uniform(cfg.wrinkle_flow_strength ?? 0.12);
  const uVellusStrength = uniform(cfg.sheen_intensity ?? 0.16);

  const uvCoord = uv();
  const baseAlbNode = orig.map ? texture(orig.map, uvCoord).rgb : vec3(0.75, 0.58, 0.50);

  // Unpack scalar PBR channels from packed RGBA map (R=thickness, G=cavity_ao, B=zone_rough*0.5, A=zone_sss*0.5)
  // with full backward compatibility for unpacked separate auxiliary textures!
  let sssThick = float(0.45);
  let cavityAo = float(1.0);
  let zoneRoughMult = float(1.0);
  let zoneSssMult = float(1.0);
  const boundAuxKeys = [];
  if (aux.pbr_packed) {
    const pk = texture(aux.pbr_packed, uvCoord);
    sssThick = pk.r;
    cavityAo = clamp(mix(float(1.0), pk.g, uCavityStrength), 0.68, 1.0);
    zoneRoughMult = clamp(pk.b.mul(2.0), 0.65, 1.35);
    zoneSssMult = clamp(pk.a.mul(2.0), 0.50, 1.55);
    boundAuxKeys.push('pbr_packed');
  } else {
    if (aux.sss_thickness) {
      sssThick = texture(aux.sss_thickness, uvCoord).r;
      boundAuxKeys.push('sss_thickness');
    }
    if (aux.cavity_ao) {
      const rawCav = texture(aux.cavity_ao, uvCoord).r;
      cavityAo = clamp(mix(float(1.0), rawCav, uCavityStrength), 0.68, 1.0);
      boundAuxKeys.push('cavity_ao');
    }
    if (aux.skin_zone_mask) {
      const zSample = texture(aux.skin_zone_mask, uvCoord);
      zoneRoughMult = clamp(zSample.r.mul(2.0), 0.65, 1.35);
      zoneSssMult = clamp(zSample.g.mul(2.0), 0.50, 1.55);
      boundAuxKeys.push('skin_zone_mask');
    }
  }

  // Dynamic expression wrinkle activation (R=brow furrow/squint, G=forehead raise, B=smile/nasolabial/lip)
  let wrinkleAct = float(0.0);
  let wrinkleMaskVec = vec3(0.0, 0.0, 0.0);
  if (aux.wrinkle_mask) {
    wrinkleMaskVec = texture(aux.wrinkle_mask, uvCoord).rgb;
    wrinkleAct = clamp(dot(wrinkleMaskVec, uWrinkleWeights), 0.0, 1.25);
    boundAuxKeys.push('wrinkle_mask');
  } else {
    const u = uvCoord.x;
    const v = uvCoord.y;
    const mBrow = float(1.0).sub(smoothstep(0.0, 0.18, length(vec2(u.sub(0.38), v.sub(0.72)))));
    const mFore = float(1.0).sub(smoothstep(0.0, 0.24, length(vec2(u.sub(0.38), v.sub(0.84)))));
    const mSmile = float(1.0).sub(smoothstep(0.0, 0.22, length(vec2(u.sub(0.38), v.sub(0.56)))));
    wrinkleMaskVec = vec3(mBrow, mFore, mSmile);
    wrinkleAct = clamp(dot(wrinkleMaskVec, uWrinkleWeights), 0.0, 1.0);
  }

  // Color node: base albedo * gentle cavity grounding * dynamic capillary compression flush
  const flushTint = mix(vec3(1.0), uWrinkleFlowTint, clamp(wrinkleAct, 0.0, 1.0).mul(uWrinkleFlowStrength));
  const finalColor = baseAlbNode.mul(mix(float(1.0), cavityAo, 0.35)).mul(flushTint);

  // R03 Roughness node: calibrated satin skin [0.40..0.88] -> ZERO plastic nose/scalp specular clipping!
  const baseRough = orig.roughnessMap
    ? texture(orig.roughnessMap, uvCoord).g.mul(orig.roughness ?? 1.0)
    : float(orig.roughness ?? 0.56);
  const finalRough = clamp(baseRough.mul(mix(float(1.0), zoneRoughMult, 0.35)).sub(clamp(wrinkleAct, 0.0, 1.0).mul(0.025)), 0.40, 0.88);

  // R03 Dual-lobe sebum oil clearcoat strictly on oily T-zone & moist lips (zoneRoughMult < 0.96); ZERO on bald scalp!
  const oilZone = float(1.0).sub(smoothstep(0.72, 0.98, zoneRoughMult));
  const finalClearcoat = clamp(uOilStrength.mul(oilZone).mul(cavityAo), 0.0, 0.11);

  // Combined tangent-space normal: primary anatomical normal + subtle distance-faded micro-pore + dynamic wrinkles
  let combinedTangentN = orig.normalMap
    ? texture(orig.normalMap, uvCoord).xyz.mul(2.0).sub(1.0)
    : vec3(0.0, 0.0, 1.0);

  const camDist = length(positionView);
  const microFade = float(1.0).sub(smoothstep(0.32, 1.55, camDist));
  if (aux.micro_normal) {
    const mn = texture(aux.micro_normal, uvCoord.mul(uMicroTile)).xyz.mul(2.0).sub(1.0);
    combinedTangentN = rnmBlendTS(combinedTangentN, mn, uMicroScale.mul(microFade));
    boundAuxKeys.push('micro_normal');
  }

  // Dynamic expression wrinkle normal perturbation (packed or procedural tangent wave fallback)
  if (aux.wrinkle_normal) {
    const wn = texture(aux.wrinkle_normal, uvCoord).xyz.mul(2.0).sub(1.0);
    combinedTangentN = rnmBlendTS(combinedTangentN, wn, wrinkleAct.mul(uWrinkleNormalStrength).mul(microFade));
    boundAuxKeys.push('wrinkle_normal');
  } else {
    const phaseFore = uvCoord.y.mul(185.0);
    const phaseBrow = uvCoord.x.mul(160.0);
    const phaseSmile = uvCoord.x.add(uvCoord.y).mul(110.0);
    const furrowGx = wrinkleMaskVec.x.mul(uWrinkleWeights.x).mul(phaseBrow.sin().mul(0.45))
      .add(wrinkleMaskVec.z.mul(uWrinkleWeights.z).mul(phaseSmile.sin().mul(0.35)));
    const furrowGy = wrinkleMaskVec.y.mul(uWrinkleWeights.y).mul(phaseFore.sin().mul(0.48))
      .add(wrinkleMaskVec.z.mul(uWrinkleWeights.z).mul(phaseSmile.sin().mul(0.28)));
    const procWrinkleN = normalize(vec3(furrowGx, furrowGy, float(1.0)));
    combinedTangentN = rnmBlendTS(combinedTangentN, procWrinkleN, clamp(wrinkleAct, 0.0, 1.0).mul(uWrinkleNormalStrength).mul(0.65).mul(microFade));
  }

  // Physically motivated chromatic SSS + backlit ear/nostril transmission driven strictly by live light direction & radiance
  const nW = normalize(normalWorld);
  const vW = normalize(cameraPosition.sub(positionWorld));
  const lDir = normalize(lightingUniforms.keyDir);
  const lCol = lightingUniforms.keyColor;
  const lStrength = lightingUniforms.keyStrength;

  // Forward wrap-diffuse terminator softening (energy-bounded, zero emission when light=0)
  const ndotl = dot(nW, lDir);
  const wrapTerm = clamp(ndotl.add(0.48).div(1.48), 0.0, 1.0).mul(float(1.0).sub(clamp(ndotl, 0.0, 1.0).mul(0.65)));

  // Backlit tissue transmission (Barré-Brisebois / Bouchard): glows through thin ears, nostrils, lips when backlit
  const rawBack = lDir.negate().add(nW.mul(0.32));
  const backLen2 = dot(rawBack, rawBack);
  const halfBack = select(backLen2.greaterThan(1e-8), rawBack.div(sqrt(backLen2)), lDir.negate());
  const backLobe = pow(max(dot(vW, halfBack), 0.0), float(3.2)).mul(0.85);
  const rimScatter = pow(float(1.0).sub(clamp(dot(nW, vW), 0.0, 1.0)), float(2.4)).mul(0.20);

  // Secondary fill/back light transmission contribution (for studio backlight & 3-point rigs)
  const bDir = normalize(lightingUniforms.backDir);
  const bRaw = bDir.negate().add(nW.mul(0.32));
  const bLen2 = dot(bRaw, bRaw);
  const bHalf = select(bLen2.greaterThan(1e-8), bRaw.div(sqrt(bLen2)), bDir.negate());
  const bLobe = pow(max(dot(vW, bHalf), 0.0), float(2.8)).mul(lightingUniforms.backStrength);

  const scatterMask = sssThick.mul(zoneSssMult).mul(uSssStrength).mul(cavityAo);
  const keyScatter = lCol.mul(clamp(lStrength, 0.0, 2.5)).mul(wrapTerm.mul(0.24).add(backLobe.mul(0.38)).add(rimScatter.mul(0.10)));
  const backScatter = lightingUniforms.backColor.mul(clamp(bLobe, 0.0, 2.4)).mul(0.42);
  const sssRadiance = baseAlbNode.mul(uSssFalloff).mul(scatterMask).mul(keyScatter.add(backScatter));

  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    metalness: 0.0,
    ior: 1.40,
    specularIntensity: Math.min(cfg.specular_intensity ?? 0.30, 0.34),
    clearcoatRoughness: Math.max(cfg.oil_specular_roughness ?? 0.44, 0.42),
    sheenRoughness: cfg.sheen_roughness ?? 0.72,
    sheenColor: new THREE.Color(0xf4ecee),
    side: orig.side,
  });

  mat.colorNode = vec4(finalColor, 1.0);
  mat.roughnessNode = finalRough;
  mat.clearcoatNode = finalClearcoat;
  mat.sheenNode = uVellusStrength.mul(cavityAo);
  mat.normalNode = normalMap(vec4(combinedTangentN.mul(0.5).add(0.5), 1.0), vec2(0.56, 0.56));
  mat.emissiveNode = sssRadiance;

  // Path-tracer stand-in for directed-lighting createPathTraced()
  mat.userData.trace = {
    map: orig.map || null,
    normalMap: orig.normalMap || null,
    roughnessMap: orig.roughnessMap || null,
    color: new THREE.Color(0xffffff),
    roughness: orig.roughness ?? 0.56,
    metalness: 0.0,
  };
  mat.userData.moppetWebGPU = {
    shader: 'skin',
    boundAuxKeys,
    debugMaps: {
      map: orig.map || null,
      normalMap: orig.normalMap || null,
      roughnessMap: orig.roughnessMap || null,
      pbr_packed: aux.pbr_packed || null,
      sss_thickness: aux.sss_thickness || null,
      cavity_ao: aux.cavity_ao || null,
      skin_zone_mask: aux.skin_zone_mask || null,
      micro_normal: aux.micro_normal || null,
      wrinkle_mask: aux.wrinkle_mask || null,
      wrinkle_normal: aux.wrinkle_normal || null,
    },
    uniforms: {
      uSssStrength,
      uSssFalloff,
      uMicroTile,
      uMicroScale,
      uCavityStrength,
      uOilStrength,
      uOilRoughness,
      uWrinkleWeights,
      uWrinkleNormalStrength,
      uWrinkleFlowStrength,
      uVellusStrength,
    },
  };
  return mat;
}

export function buildCorneaNodeMaterial(orig) {
  const nW = normalize(normalWorld);
  const vW = normalize(cameraPosition.sub(positionWorld));
  const fresnel = pow(float(1.0).sub(clamp(dot(nW, vW), 0.0, 1.0)), float(4.2));
  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    color: new THREE.Color(0xffffff),
    roughness: 0.010,
    metalness: 0.0,
    ior: 1.376,
    clearcoat: 1.0,
    clearcoatRoughness: 0.008,
    specularIntensity: 1.0,
    transparent: true,
    depthWrite: false,
    envMapIntensity: 1.60,
    side: THREE.FrontSide,
  });
  // Ultra-clear center over pupil/iris with crisp Fresnel catchlight reflection on corneal dome
  mat.opacityNode = clamp(float(0.025).add(fresnel.mul(0.24)), 0.018, 0.30);
  mat.userData.trace = {
    color: new THREE.Color(0xffffff),
    roughness: 0.01,
    metalness: 0.0,
    transmission: 0.98,
    ior: 1.376,
  };
  mat.userData.moppetWebGPU = { shader: 'cornea' };
  return mat;
}

export function buildIrisNodeMaterial(orig, cfg, lightingUniforms) {
  const uPupilScale = uniform(cfg.pupil_scale ?? 0.36);
  const uParallaxDepth = uniform(cfg.iris_parallax_depth ?? 0.018);
  const uLimbusDark = uniform(cfg.limbus_dark_scale ?? 0.50);
  const uScleraBright = uniform(cfg.sclera_brightness ?? 0.98);
  const lu = lightingUniforms || {
    keyDir: uniform(new THREE.Vector3(0.45, 0.35, 0.82).normalize()),
    keyStrength: uniform(1.0),
  };

  const uvBase = uv();
  const centered = uvBase.sub(vec2(0.5, 0.5));
  const r = length(centered);
  // R04.1 fix: iris_albedo.png draws iris diameter = 0.335 in [0..1] UV => exact UV radius is 0.1675!
  // Guard against legacy GLBs that stored 0.335 (diameter) by clamping cfg override into [0.12..0.20].
  const rawCfgR = Number(cfg.iris_radius_uv ?? 0.1675);
  const safeCfgR = rawCfgR > 0.22 ? rawCfgR * 0.5 : rawCfgR;
  const irisR = float(cfg.iris_radius_uv ?? 0.1675).mul(safeCfgR / Math.max(rawCfgR, 1e-4));
  const insideIris = float(1.0).sub(smoothstep(irisR.sub(0.008), irisR.add(0.010), r));

  // Corneal refraction parallax shift (view-dependent recessed iris plane inside corneal dome)
  const vW = normalize(cameraPosition.sub(positionWorld));
  const nW = normalize(normalWorld);
  const viewOffset = vW.sub(nW.mul(dot(vW, nW)));
  const parallaxUv = uvBase.add(vec2(viewOffset.x, viewOffset.y).mul(uParallaxDepth).mul(insideIris));
  const safeUv = clamp(parallaxUv, vec2(0.002, 0.002), vec2(0.998, 0.998));

  const sampled = orig.map ? texture(orig.map, safeUv).rgb : vec3(0.32, 0.42, 0.48);

  // R04.1 physical pupil dilation bounds: map UI slider [0.22..0.58] -> physiological [0.20..0.40] * irisR
  // (human pupil 2.3-4.7 mm inside 11.7 mm iris — NEVER consumes the iris into a black disc!).
  const pupilNorm = clamp(uPupilScale.sub(0.22).div(0.36), 0.0, 1.0);
  const pupilR = irisR.mul(mix(float(0.20), float(0.40), pupilNorm));
  const pupilMask = float(1.0).sub(smoothstep(pupilR.sub(0.0045), pupilR.add(0.0055), r));

  // Crisp anatomically placed dark limbal ring right at r = 0.955 * irisR (true cornea-sclera junction)
  const limbalRing = float(1.0).sub(smoothstep(0.0, 0.015, r.sub(irisR.mul(0.955)).abs()));
  const scleraMod = mix(vec3(uScleraBright), vec3(1.0), insideIris);

  // Subtle physical corneal-lens caustic lift across concave iris stroma (light entering cornea illuminates opposite iris wall)
  const caustic = clamp(dot(nW.negate(), lu.keyDir).mul(0.5).add(0.5), 0.0, 1.0)
    .mul(insideIris)
    .mul(float(1.0).sub(pupilMask));
  const irisStroma = sampled.mul(scleraMod)
    .mul(float(1.0).add(caustic.mul(0.22)))
    .mul(float(1.0).sub(limbalRing.mul(uLimbusDark).mul(0.28)));
  const finalIris = mix(irisStroma, vec3(0.008, 0.009, 0.012), pupilMask);

  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    normalMap: orig.normalMap || null,
    roughness: cfg.iris_roughness ?? 0.16,
    metalness: 0.0,
    specularIntensity: 0.14,
    clearcoat: 0.12,
    clearcoatRoughness: 0.10,
    side: orig.side,
  });
  mat.colorNode = vec4(finalIris, 1.0);
  // Subtle light-proportional corneal skylight scatter prevents dead pitch-black irises inside deep brow sockets
  const keyScale = clamp(lu.keyStrength, 0.0, 1.25);
  mat.emissiveNode = finalIris.mul(insideIris).mul(float(1.0).sub(pupilMask)).mul(keyScale.mul(0.055));
  mat.userData.trace = {
    map: orig.map || null,
    color: new THREE.Color(0xffffff),
    roughness: 0.14,
    metalness: 0.0,
  };
  mat.userData.moppetWebGPU = {
    shader: 'iris',
    debugMaps: {
      map: orig.map || null,
      normalMap: orig.normalMap || null,
    },
    uniforms: { uPupilScale, uParallaxDepth, uLimbusDark, uScleraBright },
  };
  return mat;
}

export function buildEyeOcclusionNodeMaterial(orig, cfg) {
  // R04 fix: Delicate warm upper-lid overhang contact shadow ONLY (zero dark lateral bars at eye corners!)
  const uvCoord = uv();
  const topShadow = smoothstep(0.56, 0.96, uvCoord.y);
  const centerEnv = smoothstep(0.05, 0.24, uvCoord.x).mul(float(1.0).sub(smoothstep(0.76, 0.95, uvCoord.x)));
  const shadowFac = clamp(topShadow.mul(centerEnv), 0.0, 1.0).mul(Math.min(cfg.eye_occlusion_opacity ?? 0.14, 0.16));

  const mat = new THREE.MeshBasicNodeMaterial({
    name: orig.name,
    transparent: true,
    depthWrite: false,
    blending: THREE.MultiplyBlending,
    premultipliedAlpha: true,
    side: THREE.FrontSide,
  });
  mat.colorNode = vec4(mix(vec3(1.0), vec3(0.28, 0.20, 0.19), shadowFac), 1.0);
  mat.userData.moppetWebGPU = { shader: 'eye_occlusion' };
  return mat;
}

export function evalPortableTearlineEdgeTaper(u) {
  const ss = (lo, hi, x) => {
    const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
    return t * t * (3 - 2 * t);
  };
  return ss(0.0, 0.18, Number(u)) * (1.0 - ss(0.82, 1.0, Number(u)));
}

export function lockAuthoritativeMeshShadows(mesh, castShadow, receiveShadow) {
  let lockedCast = Boolean(castShadow);
  let lockedReceive = Boolean(receiveShadow);
  mesh.userData = mesh.userData || {};
  mesh.userData.moppetAuthoritativeShadows = {
    get castShadow() { return lockedCast; },
    get receiveShadow() { return lockedReceive; },
    set(nextCast, nextReceive) {
      lockedCast = Boolean(nextCast);
      lockedReceive = Boolean(nextReceive);
    },
  };
  Object.defineProperty(mesh, 'castShadow', {
    get: () => lockedCast,
    set: () => {},
    enumerable: true,
    configurable: true,
  });
  Object.defineProperty(mesh, 'receiveShadow', {
    get: () => lockedReceive,
    set: () => {},
    enumerable: true,
    configurable: true,
  });
}

export function buildTearlineNodeMaterial(orig, cfg) {
  const nW = normalize(normalWorld);
  const vW = normalize(cameraPosition.sub(positionWorld));
  const fresnel = pow(float(1.0).sub(clamp(dot(nW, vW), 0.0, 1.0)), float(3.0));
  const uCoord = uv().x;
  const uEdge = smoothstep(0.0, 0.18, uCoord).mul(float(1.0).sub(smoothstep(0.82, 1.0, uCoord)));
  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    color: new THREE.Color(0xf6f0f0),
    roughness: 0.024,
    metalness: 0.0,
    ior: 1.336,
    clearcoat: 0.85,
    clearcoatRoughness: 0.018,
    specularIntensity: 0.80,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  mat.opacityNode = clamp(float(0.04).add(fresnel.mul(cfg.tearline_opacity ?? 0.22)).mul(max(uEdge, float(0.45))), 0.02, 0.28);
  mat.userData.moppetWebGPU = { shader: 'tearline' };
  return mat;
}

export function buildOralNodeMaterial(orig, kind) {
  // R05/R05.1 fix: Preserve Mouth_Color + Mouth_Roughness maps AND calibrate clearcoat/envMapIntensity
  // so enamel stays crisp while the tongue/mucosa dome never develops a broad white oval glare!
  const isTeeth = kind === 'teeth';
  const hasMap = Boolean(orig.map);
  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    map: orig.map || null,
    roughnessMap: orig.roughnessMap || null,
    normalMap: orig.normalMap || null,
    color: hasMap ? new THREE.Color(0xffffff) : new THREE.Color(isTeeth ? 0xc8beae : 0x6b2c32),
    roughness: orig.roughnessMap ? 1.0 : (isTeeth ? 0.26 : 0.34),
    metalness: 0.0,
    ior: isTeeth ? 1.56 : 1.38,
    clearcoat: isTeeth ? 0.28 : 0.14,
    clearcoatRoughness: isTeeth ? 0.22 : 0.34,
    specularIntensity: isTeeth ? 0.30 : 0.24,
    envMapIntensity: isTeeth ? 0.24 : 0.18,
    side: orig.side,
  });
  mat.userData.trace = {
    map: orig.map || null,
    color: mat.color,
    roughness: mat.roughness,
    metalness: 0.0,
  };
  mat.userData.moppetWebGPU = {
    shader: kind,
    boundAuxKeys: [orig.map ? 'map' : null, orig.roughnessMap ? 'roughnessMap' : null].filter(Boolean),
    debugMaps: {
      map: orig.map || null,
      roughnessMap: orig.roughnessMap || null,
      normalMap: orig.normalMap || null,
    },
  };
  return mat;
}

export function buildHairCardNodeMaterial(orig, kind, cfg, auxOrHasVCol = false, maybeAux = {}) {
  const hasVertexColors = typeof auxOrHasVCol === 'boolean' ? auxOrHasVCol : Boolean(auxOrHasVCol?.hasVertexColors);
  const aux = (auxOrHasVCol && typeof auxOrHasVCol === 'object') ? auxOrHasVCol : (maybeAux || {});
  const isBrow = kind === 'eyebrow';
  const isFacial = kind === 'facial_hair';
  const isScalpCard = kind === 'hair_card';
  const useVCol = Boolean(orig.vertexColors || hasVertexColors);
  const uvCoord = uv();
  const baseTex = orig.map
    ? texture(orig.map, uvCoord)
    : vec4(isBrow || isFacial ? vec3(0.23, 0.18, 0.16) : vec3(0.65, 0.58, 0.50), float(1.0));
  const mat = new THREE.MeshPhysicalNodeMaterial({
    name: orig.name,
    map: orig.map || null,
    vertexColors: useVCol,
    color: orig.map || useVCol
      ? new THREE.Color(0xffffff)
      : new THREE.Color(isBrow || isFacial ? 0x3b2f28 : (isScalpCard ? 0x100e10 : 0x1e1816)),
    roughness: isScalpCard ? (cfg.roughness ?? 0.32) : (isFacial ? 0.50 : (isBrow ? 0.48 : 0.44)),
    metalness: 0.0,
    sheen: isScalpCard ? 0.48 : (isFacial ? 0.28 : 0.30),
    sheenRoughness: isScalpCard ? 0.42 : 0.56,
    sheenColor: new THREE.Color(isScalpCard ? 0xe6dfd8 : 0xd8cfc8),
    alphaTest: isScalpCard ? (cfg.alpha_test ?? 0.38) : (isFacial ? 0.16 : (isBrow ? 0.16 : 0.24)),
    alphaHash: isScalpCard && cfg.alpha_hash === true,
    transparent: false,
    depthWrite: true,
    side: THREE.DoubleSide,
  });
  if (orig.map) {
    orig.map.anisotropy = Math.max(orig.map.anisotropy || 1, 8);
    // Mipmap coverage boost keeps thin tapered card tips & facial fibers solid at distant LODs.
    const alphaRaw = baseTex.a;
    mat.opacityNode = isScalpCard
      ? clamp(alphaRaw.mul(1.18), 0.0, 1.0)
      : (isFacial ? clamp(alphaRaw.mul(1.22), 0.0, 1.0) : alphaRaw);
  }
  if (isScalpCard && aux.hair_flow) {
    const fSamp = texture(aux.hair_flow, uvCoord);
    const idJit = float(0.90).add(fSamp.b.mul(0.20));
    mat.colorNode = vec4(baseTex.rgb.mul(idJit), 1.0);
  }
  mat.userData.moppetWebGPU = {
    shader: kind,
    vertexColors: useVCol,
    twoPassSupported: isScalpCard,
    debugMaps: {
      map: orig.map || null,
      hair_flow: aux.hair_flow || null,
    },
  };
  return mat;
}

/**
 * Automatically upgrade every moppet material on a loaded glTF scene to WebGPU TSL NodeMaterials.
 * Also supports models without `extras.moppet` by matching standard moppet material/mesh naming conventions.
 */
export async function upgradeMoppetMaterialsWebGPU(root, gltfParser, lightingUniforms) {
  const lu = lightingUniforms || {
    keyDir: uniform(new THREE.Vector3(0.45, 0.35, 0.82).normalize()),
    keyColor: uniform(new THREE.Color(1.0, 0.98, 0.96)),
    keyStrength: uniform(1.0),
    backDir: uniform(new THREE.Vector3(0.0, 0.25, -0.95).normalize()),
    backColor: uniform(new THREE.Color(1.0, 0.95, 0.90)),
    backStrength: uniform(0.35),
  };

  const skinMaterials = [];
  const irisMaterials = [];
  const upgradedMap = new Map();
  let upgradedCount = 0;

  const meshes = [];
  root.traverse((o) => {
    if (o.isMesh) meshes.push(o);
  });

  for (const mesh of meshes) {
    const origMats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const nextMats = [];
    for (const orig of origMats) {
      if (!orig) {
        nextMats.push(orig);
        continue;
      }
      if (upgradedMap.has(orig)) {
        nextMats.push(upgradedMap.get(orig));
        continue;
      }

      const cfg = orig.userData?.moppet || {};
      const nlow = `${orig.name || ''} ${mesh.name || ''}`.toLowerCase();
      let shader = cfg.shader || null;
      if (!shader) {
        if (nlow.includes('cornea')) shader = 'cornea';
        else if (nlow.includes('iris')) shader = 'iris';
        else if (nlow.includes('occlusion')) shader = 'eye_occlusion';
        else if (nlow.includes('tear')) shader = 'tearline';
        else if (nlow.includes('lash')) shader = 'eyelash';
        else if (nlow.includes('brow')) shader = 'eyebrow';
        else if (nlow.includes('facial_hair') || nlow.includes('stubble') || nlow.includes('beard')) shader = 'facial_hair';
        else if (nlow.includes('teeth')) shader = 'teeth';
        else if (nlow.includes('mouth')) shader = 'mouth';
        else if (nlow.includes('tongue') || nlow.includes('gum')) shader = 'tongue';
        else if (nlow.includes('skin') || nlow.includes('body') || nlow.includes('head')) shader = 'skin';
      }

      if (!shader) {
        nextMats.push(orig);
        continue;
      }

      let built = orig;
      if (shader === 'skin') {
        const auxIdx = cfg.aux_texture_indices || {};
        const pbrPacked = await loadEmbeddedAuxTexture(gltfParser, auxIdx.pbr_packed, false);
        const aux = {
          pbr_packed: pbrPacked,
          sss_thickness: pbrPacked ? null : await loadEmbeddedAuxTexture(gltfParser, auxIdx.sss_thickness, false),
          micro_normal: await loadEmbeddedAuxTexture(gltfParser, auxIdx.micro_normal, false),
          skin_zone_mask: pbrPacked ? null : await loadEmbeddedAuxTexture(gltfParser, auxIdx.skin_zone_mask, false),
          cavity_ao: pbrPacked ? null : await loadEmbeddedAuxTexture(gltfParser, auxIdx.cavity_ao, false),
          wrinkle_mask: await loadEmbeddedAuxTexture(gltfParser, auxIdx.wrinkle_mask, false),
          wrinkle_normal: await loadEmbeddedAuxTexture(gltfParser, auxIdx.wrinkle_normal, false),
        };
        built = buildSkinNodeMaterial(orig, cfg, aux, lu);
        skinMaterials.push(built);
      } else if (shader === 'cornea') {
        built = buildCorneaNodeMaterial(orig);
      } else if (shader === 'iris') {
        built = buildIrisNodeMaterial(orig, cfg, lu);
        irisMaterials.push(built);
      } else if (shader === 'eye_occlusion') {
        built = buildEyeOcclusionNodeMaterial(orig, cfg);
      } else if (shader === 'tearline') {
        built = buildTearlineNodeMaterial(orig, cfg);
      } else if (shader === 'teeth' || shader === 'tongue' || shader === 'mouth') {
        built = buildOralNodeMaterial(orig, shader);
      } else if (shader === 'eyelash' || shader === 'eyebrow' || shader === 'facial_hair' || shader === 'hair_card') {
        const auxIdx = cfg.aux_texture_indices || {};
        const aux = shader === 'hair_card'
          ? { hair_flow: await loadEmbeddedAuxTexture(gltfParser, auxIdx.hair_flow, false) }
          : {};
        built = buildHairCardNodeMaterial(orig, shader, cfg, Boolean(mesh.geometry?.attributes?.color), aux);
      }

      upgradedMap.set(orig, built);
      nextMats.push(built);
      upgradedCount++;
    }
    mesh.material = Array.isArray(mesh.material) ? nextMats : nextMats[0];
    // Transparent eye layers & delicate eyelash cards should not cast opaque shadow bars onto sclera!
    const mn = (mesh.name || '').toLowerCase();
    const isEyeOverlay = mn.includes('cornea') || mn.includes('occlusion') || mn.includes('tear') || mn.includes('lash');
    const isIrisMesh = mn.includes('iris');
    const isThinCard = mn.includes('brow') || mn.includes('facial_hair') || mn.includes('stubble');
    const isOral = mn.includes('mouth') || mn.includes('teeth') || mn.includes('tongue');
    lockAuthoritativeMeshShadows(
      mesh,
      !isEyeOverlay && !isThinCard && !isOral && !isIrisMesh,
      !isEyeOverlay && !isIrisMesh,
    );
  }

  return {
    upgradedCount,
    skinMaterials,
    irisMaterials,
    lightingUniforms: lu,
    setWrinkleWeights(wBrow, wForehead, wSmile) {
      for (const m of skinMaterials) {
        m.userData.moppetWebGPU.uniforms.uWrinkleWeights.value.set(wBrow, wForehead, wSmile);
      }
    },
    setPupilScale(scale) {
      for (const m of irisMaterials) {
        m.userData.moppetWebGPU.uniforms.uPupilScale.value = scale;
      }
    },
    setSkinSubsurface(strength) {
      for (const m of skinMaterials) {
        m.userData.moppetWebGPU.uniforms.uSssStrength.value = strength;
      }
    },
  };
}
