/**
 * moppet-materials.js — Zero-dependency Three.js (0.187+) Digital Human Shaders v2.
 *
 * Automatically upgrades glTF materials that carry `userData.moppet` (from glTF `extras.moppet`):
 *   - skin:          10-zone roughness/SSS mask + cavity AO + dual-lobe oil/sheen + chromatic RGB SSS falloff + micro-pore normal
 *   - cornea:        Glossy refractive clearcoat corneal dome (IOR 1.38, crisp studio catchlights)
 *   - iris:          Parametric Digital Human Eye shader + view-dependent corneal parallax refraction
 *   - eye_occlusion: Calibrated soft upper-lid & eye-corner MultiplyBlending ambient shadow
 *   - tearline:      Fresnel-modulated wet specular meniscus (IOR 1.35, clearcoat 1.0, polygonOffset)
 *   - hair_card:     Two-pass opaque core + alphaHash fringe + true multi-light Marschner/Kajiya-Kay + UV-derivative tangent + dual dye
 *   - eyelash/brow:  Soft alphaHash double-sided strand cards
 *
 * Complete no-op on models without `extras.moppet`.
 */

async function loadEmbeddedAuxTexture(parser, texIdx, isSRGB, T) {
  if (!parser || typeof texIdx !== 'number') return null;
  try {
    const tex = await parser.getDependency('texture', texIdx);
    if (tex) {
      tex.colorSpace = isSRGB ? T.SRGBColorSpace : T.NoColorSpace;
      tex.wrapS = T.RepeatWrapping;
      tex.wrapT = T.RepeatWrapping;
      tex.needsUpdate = true;
    }
    return tex;
  } catch {
    return null;
  }
}

function toLinearColor(T, arr, fallback) {
  const c = Array.isArray(arr) && arr.length >= 3 ? arr : fallback;
  return new T.Color().setRGB(c[0], c[1], c[2], T.SRGBColorSpace);
}

// ============================================================================
// 1. Skin Shader v2 (10-Zone Roughness/SSS + Cavity AO + Dual-Lobe + RGB SSS)
// ============================================================================

function buildSkinMaterial(T, orig, cfg, aux) {
  const oilStrength = cfg.oil_specular_strength ?? 0.16;
  const oilRoughness = cfg.oil_specular_roughness ?? 0.28;
  const mat = new T.MeshPhysicalMaterial({
    name: orig.name,
    map: orig.map || null,
    normalMap: orig.normalMap || null,
    normalScale: orig.normalScale ? orig.normalScale.clone() : new T.Vector2(0.85, 0.85),
    roughnessMap: orig.roughnessMap || null,
    roughness: orig.roughness ?? 0.56,
    metalness: 0.0,
    specularIntensity: cfg.specular_intensity ?? 0.48,
    clearcoat: oilStrength,
    clearcoatRoughness: oilRoughness,
    sheen: cfg.sheen_intensity ?? 0.22,
    sheenRoughness: cfg.sheen_roughness ?? 0.68,
    sheenColor: new T.Color(0xf6eef2),
    side: orig.side,
  });

  const sssStrength = cfg.sss_strength ?? 0.38;
  // Chromatic RGB SSS falloff (warm crimson-orange for human skin, cool violet-blue for alien lavender skin)
  const sssFalloff = toLinearColor(T, cfg.sss_falloff_rgb || cfg.sss_tint, [0.85, 0.34, 0.28]);
  const sssMap = aux.sss_thickness || null;
  const microMap = aux.micro_normal || null;
  const zoneMaskMap = aux.skin_zone_mask || null;
  const cavityAoMap = aux.cavity_ao || null;
  const microTile = cfg.micro_normal_tile ?? 26.0;
  const microScale = cfg.micro_normal_scale ?? 0.28;
  const cavityStrength = cfg.cavity_ao_strength ?? 0.72;
  const wrinkleMaskMap = aux.wrinkle_mask || null;
  const wrinkleWeights = Array.isArray(cfg.wrinkle_weights) && cfg.wrinkle_weights.length >= 3
    ? new T.Vector3(cfg.wrinkle_weights[0], cfg.wrinkle_weights[1], cfg.wrinkle_weights[2])
    : new T.Vector3(0.0, 0.0, 0.0);
  const wrinkleFlowTint = toLinearColor(T, cfg.wrinkle_flow_tint, [0.92, 0.38, 0.34]);
  const wrinkleFlowStrength = cfg.wrinkle_flow_strength ?? 0.16;
  const toonMode = cfg.toon_mode ? 1.0 : 0.0;
  const toonSteps = cfg.toon_steps ?? 3.0;

  mat.defines = { ...(mat.defines || {}), USE_UV: '' };

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSssStrength = { value: sssStrength };
    shader.uniforms.uSssFalloff = { value: sssFalloff };
    shader.uniforms.uHasSssMap = { value: sssMap ? 1.0 : 0.0 };
    shader.uniforms.uSssMap = { value: sssMap };
    shader.uniforms.uHasMicroNrm = { value: microMap ? 1.0 : 0.0 };
    shader.uniforms.uMicroNrm = { value: microMap };
    shader.uniforms.uMicroTile = { value: microTile };
    shader.uniforms.uMicroScale = { value: microScale };
    shader.uniforms.uHasZoneMask = { value: zoneMaskMap ? 1.0 : 0.0 };
    shader.uniforms.uZoneMask = { value: zoneMaskMap };
    shader.uniforms.uHasCavityAo = { value: cavityAoMap ? 1.0 : 0.0 };
    shader.uniforms.uCavityAo = { value: cavityAoMap };
    shader.uniforms.uCavityStrength = { value: cavityStrength };
    shader.uniforms.uHasWrinkleMask = { value: wrinkleMaskMap ? 1.0 : 0.0 };
    shader.uniforms.uWrinkleMask = { value: wrinkleMaskMap };
    shader.uniforms.uWrinkleWeights = { value: wrinkleWeights };
    shader.uniforms.uWrinkleFlowTint = { value: wrinkleFlowTint };
    shader.uniforms.uWrinkleFlowStrength = { value: wrinkleFlowStrength };
    shader.uniforms.uToonMode = { value: toonMode };
    shader.uniforms.uToonSteps = { value: toonSteps };
    mat.userData.moppetShaderUniforms = shader.uniforms;

    shader.fragmentShader =
      `uniform float uSssStrength;
uniform vec3 uSssFalloff;
uniform float uHasSssMap;
uniform sampler2D uSssMap;
uniform float uHasMicroNrm;
uniform sampler2D uMicroNrm;
uniform float uMicroTile;
uniform float uMicroScale;
uniform float uHasZoneMask;
uniform sampler2D uZoneMask;
uniform float uHasCavityAo;
uniform sampler2D uCavityAo;
uniform float uCavityStrength;
uniform float uHasWrinkleMask;
uniform sampler2D uWrinkleMask;
uniform vec3 uWrinkleWeights;
uniform vec3 uWrinkleFlowTint;
uniform float uWrinkleFlowStrength;
uniform float uToonMode;
uniform float uToonSteps;
` + shader.fragmentShader;

    // 10-zone per-pixel roughness modulation (T-zone oilier vs cheek matte vs moist lips/inner-lid)
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <roughnessmap_fragment>',
      `#include <roughnessmap_fragment>
      float cbZoneRoughMult = 1.0;
      float cbZoneSssMult = 1.0;
      float cbCavityAo = 1.0;
      #ifdef USE_UV
        if (uHasZoneMask > 0.5) {
          vec4 zSample = texture2D(uZoneMask, vUv);
          cbZoneRoughMult = clamp(zSample.r * 2.0, 0.50, 1.55);
          cbZoneSssMult = clamp(zSample.g * 2.0, 0.45, 1.65);
          roughnessFactor = clamp(roughnessFactor * cbZoneRoughMult, 0.14, 0.96);
        }
        if (uHasCavityAo > 0.5) {
          float rawCav = texture2D(uCavityAo, vUv).r;
          cbCavityAo = mix(1.0, rawCav, uCavityStrength);
        }
      #endif`
    );

    // Distance-faded micro-pore normal perturbation in proper tangent space (W-109)
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <normal_fragment_maps>',
      `#include <normal_fragment_maps>
      #ifdef USE_UV
        if (uHasMicroNrm > 0.5) {
          float camDist = length(vViewPosition);
          float distFade = clamp(1.0 - smoothstep(0.35, 1.8, camDist), 0.0, 1.0);
          vec3 mn = texture2D(uMicroNrm, vUv * uMicroTile).xyz * 2.0 - 1.0;
          vec3 dPxM = dFdx(-vViewPosition);
          vec3 dPyM = dFdy(-vViewPosition);
          vec2 dUxM = dFdx(vUv);
          vec2 dUyM = dFdy(vUv);
          float detM = dUxM.x * dUyM.y - dUxM.y * dUyM.x;
          if (abs(detM) > 1e-6) {
            vec3 tM = normalize((dPxM * dUyM.y - dPyM * dUxM.y) / detM);
            vec3 bM = normalize((-dPxM * dUyM.x + dPyM * dUxM.x) / detM);
            normal = normalize(normal + (tM * mn.x + bM * mn.y) * (uMicroScale * distFade));
          }
        }
      #endif`
    );

    // Dual-lobe specular oil modulation: stronger clearcoat sheen on oilier T-zone & moist lips, attenuated in cavities
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_physical_fragment>',
      `#include <lights_physical_fragment>
      #ifdef USE_CLEARCOAT
        float cbOilZone = clamp(1.35 - 0.55 * cbZoneRoughMult, 0.35, 1.25);
        material.clearcoat *= cbOilZone * cbCavityAo;
      #endif`
    );

    // Chromatic RGB wrap-diffuse Subsurface Scattering + localized nostril/lip/pore cavity AO
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_fragment_end>',
      `#include <lights_fragment_end>
      {
        float sssThick = 0.5;
        #ifdef USE_UV
          if (uHasSssMap > 0.5) {
            sssThick = texture2D(uSssMap, vUv).r;
          }
        #endif
        vec3 viewDir = normalize(vViewPosition);
        float ndotv = clamp(dot(geometryNormal, viewDir), 0.0, 1.0);
        float wrapAccum = 0.0;
        vec3 sssLightAccum = vec3(0.0);
        #if NUM_DIR_LIGHTS > 0
          for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
            vec3 lColS = directionalLights[i].color;
            if (dot(lColS, lColS) > 1e-6) {
              float ndotl = dot(geometryNormal, directionalLights[i].direction);
              float wrapTerm = clamp((ndotl + 0.55) / 1.55, 0.0, 1.0) * (1.0 - clamp(ndotl, 0.0, 1.0) * 0.55);
              sssLightAccum += lColS * wrapTerm;
              wrapAccum += 1.0;
            }
          }
        #endif
        float grazingWrap = pow(1.0 - ndotv, 1.85) * 0.42 + 0.14;
        vec3 scatterScale = uSssFalloff * uSssStrength * sssThick * cbZoneSssMult;
        vec3 sssDirect = (wrapAccum > 0.5 ? (sssLightAccum / wrapAccum) : vec3(1.0)) * diffuseColor.rgb * scatterScale * (0.35 + grazingWrap);
        vec3 sssIndirect = diffuseColor.rgb * scatterScale * grazingWrap;
        reflectedLight.directDiffuse = reflectedLight.directDiffuse * cbCavityAo + sssDirect * 0.42;
        reflectedLight.indirectDiffuse = reflectedLight.indirectDiffuse * cbCavityAo + sssIndirect * 0.24;
        reflectedLight.indirectSpecular *= mix(1.0, cbCavityAo, 0.65);

        // Expression wrinkle capillary blood-flow compression flush
        #ifdef USE_UV
          if (uHasWrinkleMask > 0.5) {
            vec3 wM = texture2D(uWrinkleMask, vUv).rgb;
            float wAct = clamp(dot(wM, uWrinkleWeights), 0.0, 1.0);
            if (wAct > 0.001) {
              vec3 flushTint = mix(vec3(1.0), uWrinkleFlowTint, wAct * uWrinkleFlowStrength);
              reflectedLight.directDiffuse *= flushTint;
              reflectedLight.indirectDiffuse *= flushTint;
            }
          }
        #endif

        // Optional stylized cel/toon quantization mode (CC5 ICToonShading equivalent)
        if (uToonMode > 0.5) {
          float lum = max(dot(reflectedLight.directDiffuse, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
          float qLum = floor(lum * uToonSteps + 0.5) / max(uToonSteps, 1.0);
          reflectedLight.directDiffuse *= clamp(qLum / lum, 0.35, 1.65);
          float toonRim = smoothstep(0.62, 0.92, 1.0 - ndotv) * 0.18;
          reflectedLight.indirectDiffuse += diffuseColor.rgb * toonRim;
        }
      }`
    );
  };

  mat.customProgramCacheKey = () =>
    `moppet_skin_v2_${sssMap ? 1 : 0}_${microMap ? 1 : 0}_${zoneMaskMap ? 1 : 0}_${cavityAoMap ? 1 : 0}_${wrinkleMaskMap ? 1 : 0}_${toonMode > 0.5 ? 1 : 0}`;
  return mat;
}

// ============================================================================
// 2. True 4-Layer Digital Human Eye Shaders (Cornea, Iris, EyeOcclusion, Tearline)
// ============================================================================

function buildCorneaMaterial(T, orig) {
  return new T.MeshPhysicalMaterial({
    name: orig.name,
    color: new T.Color(0xffffff),
    roughness: 0.01,
    metalness: 0.0,
    ior: 1.38,
    clearcoat: 0.85,
    clearcoatRoughness: 0.008,
    specularIntensity: 0.75,
    transparent: true,
    opacity: 0.03,
    depthWrite: false,
    envMapIntensity: 1.25,
  });
}

function buildIrisMaterial(T, orig, cfg) {
  const mat = new T.MeshPhysicalMaterial({
    name: orig.name,
    map: orig.map || null,
    normalMap: orig.normalMap || null,
    roughness: cfg.iris_roughness ?? 0.14,
    metalness: 0.0,
    specularIntensity: 0.08,
    clearcoat: 0.0,
    side: orig.side,
  });

  const hasTint = Array.isArray(cfg.iris_color) && cfg.iris_color.length >= 3;
  const irisColor = toLinearColor(T, cfg.iris_color, [1.0, 1.0, 1.0]);
  const irisInnerColor = toLinearColor(T, cfg.iris_inner_color, [0.76, 0.58, 0.36]);
  const irisInnerScale = cfg.iris_inner_scale ?? 0.42;
  const limbusDarkScale = cfg.limbus_dark_scale ?? 0.55;
  const pupilScale = cfg.pupil_scale ?? 0.36;
  const scleraBrightness = cfg.sclera_brightness ?? 0.94;
  const eyeCornerTint = toLinearColor(T, cfg.eye_corner_tint, [0.92, 0.78, 0.78]);
  const parallaxDepth = cfg.iris_parallax_depth ?? 0.028;
  const irisRadiusUv = cfg.iris_radius_uv ?? 0.335;

  mat.defines = { ...(mat.defines || {}), USE_UV: '' };

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uIrisHasTint = { value: hasTint ? 1.0 : 0.0 };
    shader.uniforms.uIrisColor = { value: irisColor };
    shader.uniforms.uIrisInnerColor = { value: irisInnerColor };
    shader.uniforms.uIrisInnerScale = { value: irisInnerScale };
    shader.uniforms.uLimbusDarkScale = { value: limbusDarkScale };
    shader.uniforms.uPupilScale = { value: pupilScale };
    shader.uniforms.uScleraBrightness = { value: scleraBrightness };
    shader.uniforms.uEyeCornerTint = { value: eyeCornerTint };
    shader.uniforms.uIrisParallaxDepth = { value: parallaxDepth };
    shader.uniforms.uIrisRadiusUv = { value: irisRadiusUv };

    shader.fragmentShader =
      `uniform float uIrisHasTint;
uniform vec3 uIrisColor;
uniform vec3 uIrisInnerColor;
uniform float uIrisInnerScale;
uniform float uLimbusDarkScale;
uniform float uPupilScale;
uniform float uScleraBrightness;
uniform vec3 uEyeCornerTint;
uniform float uIrisParallaxDepth;
uniform float uIrisRadiusUv;
` + shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `#ifdef USE_UV
        vec2 cbEyeUv = vUv;
        vec2 cbCentered = (vUv - vec2(0.5)) * 2.0;
        float cbR = length(cbCentered);
        // Subtle view-dependent corneal parallax refraction inside iris disc (IOR 1.38)
        float cbIrisMask = 1.0 - smoothstep(uIrisRadiusUv - 0.02, uIrisRadiusUv + 0.015, cbR);
        if (cbIrisMask > 0.001 && uIrisParallaxDepth > 0.0001) {
          vec3 cbN = normalize(vNormal);
          vec3 cbV = normalize(vViewPosition);
          vec3 dPx = dFdx(-vViewPosition);
          vec3 dPy = dFdy(-vViewPosition);
          vec2 dUx = dFdx(vUv);
          vec2 dUy = dFdy(vUv);
          float cbDet = dUx.x * dUy.y - dUx.y * dUy.x;
          if (abs(cbDet) > 1e-6) {
            vec3 cbT = normalize((dPx * dUy.y - dPy * dUx.y) / cbDet);
            vec3 cbB = normalize((-dPx * dUy.x + dPy * dUx.x) / cbDet);
            vec3 cbVts = normalize(vec3(dot(cbV, cbT), dot(cbV, cbB), max(0.15, dot(cbV, cbN))));
            vec3 cbRefr = refract(-cbVts, vec3(0.0, 0.0, 1.0), 1.0 / 1.38);
            float cbDepth = cbIrisMask * (1.0 - smoothstep(0.0, uIrisRadiusUv, cbR) * 0.35);
            cbEyeUv = clamp(vUv + cbRefr.xy * uIrisParallaxDepth * cbDepth, vec2(0.001), vec2(0.999));
          }
        }
        #ifdef USE_MAP
          vec4 sampledDiffuseColor = texture2D(map, cbEyeUv);
          diffuseColor *= sampledDiffuseColor;
        #endif
        vec2 cbCenteredP = (cbEyeUv - vec2(0.5)) * 2.0;
        float cbRp = length(cbCenteredP);
        float cbNormR = clamp(cbRp / max(uIrisRadiusUv, 0.05), 0.0, 1.5);
        float cbInIris = 1.0 - smoothstep(0.94, 1.04, cbNormR);

        // Parametric iris tint + collarette inner ring + dark limbus + crisp pupil
        if (cbInIris > 0.001) {
          vec3 irisBase = diffuseColor.rgb;
          if (uIrisHasTint > 0.5) {
            float lumI = dot(irisBase, vec3(0.2126, 0.7152, 0.0722));
            irisBase = mix(irisBase, uIrisColor * max(lumI * 1.45, 0.12), 0.72);
          }
          float innerRing = (1.0 - smoothstep(uPupilScale, max(uPupilScale + 0.05, uIrisInnerScale), cbNormR))
            * smoothstep(uPupilScale * 0.85, uPupilScale + 0.06, cbNormR);
          irisBase = mix(irisBase, irisBase * uIrisInnerColor * 1.45, innerRing * 0.45);
          float limbus = exp(-pow((cbNormR - 0.94) / 0.09, 2.0));
          irisBase *= (1.0 - limbus * clamp(uLimbusDarkScale, 0.0, 0.95) * 0.65);
          float pupilMask = 1.0 - smoothstep(uPupilScale - 0.04, uPupilScale + 0.03, cbNormR);
          irisBase = mix(irisBase, vec3(0.005, 0.005, 0.007), pupilMask);
          diffuseColor.rgb = mix(diffuseColor.rgb, irisBase, cbInIris);
        } else {
          // Sclera brightness + peripheral eye-corner vascular warmth
          float periph = smoothstep(uIrisRadiusUv + 0.06, 0.95, cbRp);
          diffuseColor.rgb *= uScleraBrightness * mix(vec3(1.0), uEyeCornerTint, periph * 0.55);
        }
      #else
        #include <map_fragment>
      #endif`
    );
  };

  mat.customProgramCacheKey = () => `moppet_iris_v2_${orig.map ? 1 : 0}_${hasTint ? 1 : 0}`;
  return mat;
}

function buildEyeOcclusionMaterial(T, orig, cfg) {
  const occOpacity = cfg.eye_occlusion_opacity ?? 0.34;
  const occColor = toLinearColor(T, cfg.eye_occlusion_color, [0.16, 0.12, 0.15]);

  const mat = new T.MeshBasicMaterial({
    name: orig.name,
    color: new T.Color(0xffffff),
    transparent: true,
    opacity: occOpacity,
    blending: T.MultiplyBlending,
    premultipliedAlpha: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    visible: true,
    side: orig.side,
  });

  mat.defines = { ...(mat.defines || {}), USE_UV: '' };

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uOccOpacity = { value: occOpacity };
    shader.uniforms.uOccColor = { value: occColor };

    shader.fragmentShader =
      `uniform float uOccOpacity;
uniform vec3 uOccColor;
` + shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      `{
        float shadowW = 1.0;
        #ifdef USE_UV
          // Soft upper-lid & inner/outer eye-corner ambient shadow gradient (fades cleanly to 0 across lower center)
          float upperLid = smoothstep(0.32, 0.92, vUv.y);
          float cornerAo = pow(abs(vUv.x - 0.5) * 2.0, 1.8) * 0.65;
          float edgeFade = smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.88, vUv.x) * smoothstep(0.0, 0.14, vUv.y);
          shadowW = clamp((upperLid * 0.88 + cornerAo) * edgeFade, 0.0, 1.0);
        #endif
        // Under MultiplyBlending (dst * src), vec3(1.0) is perfectly transparent and uOccColor softly darkens lid shadow
        outgoingLight = mix(vec3(1.0), uOccColor, shadowW * uOccOpacity);
        diffuseColor.a = 1.0;
      }
      #include <opaque_fragment>`
    );
  };

  mat.customProgramCacheKey = () => 'moppet_eye_occlusion_v2';
  return mat;
}

function buildTearlineMaterial(T, orig, cfg) {
  const baseOpacity = cfg.tearline_opacity ?? 0.28;
  const mat = new T.MeshPhysicalMaterial({
    name: orig.name,
    color: new T.Color(0xf8f4f6),
    ior: cfg.tearline_ior ?? 1.35,
    roughness: cfg.tearline_roughness ?? 0.03,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    specularIntensity: 1.0,
    transparent: true,
    opacity: baseOpacity,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    envMapIntensity: 1.45,
    visible: true,
    side: orig.side,
  });

  mat.defines = { ...(mat.defines || {}), USE_UV: '' };

  mat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      `{
        vec3 cbV = normalize(vViewPosition);
        vec3 cbN = normalize(vNormal);
        float cbNdotV = clamp(abs(dot(cbN, cbV)), 0.0, 1.0);
        // Subtle Fresnel wet meniscus gleam at grazing angles without milky straight-on white bars
        float cbFresnel = pow(1.0 - cbNdotV, 2.6);
        float cbSoftEdge = 1.0;
        #ifdef USE_UV
          cbSoftEdge = smoothstep(0.0, 0.16, vUv.x) * smoothstep(1.0, 0.84, vUv.x)
            * smoothstep(0.0, 0.22, vUv.y) * smoothstep(1.0, 0.78, vUv.y);
        #endif
        diffuseColor.a *= clamp((0.10 + 0.90 * cbFresnel) * cbSoftEdge, 0.0, 0.85);
      }
      #include <opaque_fragment>`
    );
  };

  mat.customProgramCacheKey = () => 'moppet_tearline_v2';
  return mat;
}

// ============================================================================
// 3. Marschner / Kajiya-Kay Hair Shader v2 (True Scene Lights + Flow Tangent + Dual Dye)
// ============================================================================

function buildHairCardMaterial(T, orig, cfg, aux, passKind) {
  const isCore = passKind === 'core';
  const mat = new T.MeshPhysicalMaterial({
    name: `${orig.name}_${passKind}`,
    map: orig.map || null,
    normalMap: orig.normalMap || null,
    normalScale: orig.normalScale ? orig.normalScale.clone() : new T.Vector2(0.85, 0.85),
    roughness: cfg.roughness ?? 0.36,
    metalness: 0.0,
    specularIntensity: 0.55,
    side: T.DoubleSide,
    alphaTest: isCore ? (cfg.core_alpha_cutoff ?? 0.62) : 0.0,
    alphaHash: !isCore,
    transparent: false,
    depthWrite: isCore,
  });

  const flowMap = aux.flow_id_rt || null;
  const dyeMaskMap = aux.dye_mask || null;
  const pShift = cfg.anisotropy_primary_shift ?? 0.08;
  const sShift = cfg.anisotropy_secondary_shift ?? -0.14;
  const anisoStr = cfg.anisotropy_strength ?? 0.68;
  const baseColorMapStrength = cfg.base_color_map_strength ?? 1.0;
  const rootCol = toLinearColor(T, cfg.hair_root_color, [0.36, 0.31, 0.27]);
  const tipCol = toLinearColor(T, cfg.hair_tip_color, [0.88, 0.83, 0.76]);
  const dyeColorA = toLinearColor(T, cfg.dye_color_a, [1.0, 1.0, 1.0]);
  const dyeStrengthA = cfg.dye_strength_a ?? 0.0;
  const dyeColorB = toLinearColor(T, cfg.dye_color_b, [1.0, 1.0, 1.0]);
  const dyeStrengthB = cfg.dye_strength_b ?? 0.0;

  mat.defines = { ...(mat.defines || {}), USE_UV: '' };

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uHasFlow = { value: flowMap ? 1.0 : 0.0 };
    shader.uniforms.uFlowMap = { value: flowMap };
    shader.uniforms.uHasDyeMask = { value: dyeMaskMap ? 1.0 : 0.0 };
    shader.uniforms.uDyeMask = { value: dyeMaskMap };
    shader.uniforms.uPrimaryShift = { value: pShift };
    shader.uniforms.uSecondaryShift = { value: sShift };
    shader.uniforms.uAnisoStrength = { value: anisoStr };
    shader.uniforms.uBaseColorMapStrength = { value: baseColorMapStrength };
    shader.uniforms.uRootColor = { value: rootCol };
    shader.uniforms.uTipColor = { value: tipCol };
    shader.uniforms.uDyeColorA = { value: dyeColorA };
    shader.uniforms.uDyeStrengthA = { value: dyeStrengthA };
    shader.uniforms.uDyeColorB = { value: dyeColorB };
    shader.uniforms.uDyeStrengthB = { value: dyeStrengthB };

    shader.fragmentShader =
      `uniform float uHasFlow;
uniform sampler2D uFlowMap;
uniform float uHasDyeMask;
uniform sampler2D uDyeMask;
uniform float uPrimaryShift;
uniform float uSecondaryShift;
uniform float uAnisoStrength;
uniform float uBaseColorMapStrength;
uniform vec3 uRootColor;
uniform vec3 uTipColor;
uniform vec3 uDyeColorA;
uniform float uDyeStrengthA;
uniform vec3 uDyeColorB;
uniform float uDyeStrengthB;
float moppetKajiyaSpec(vec3 T, vec3 V, vec3 L, float expPow) {
  vec3 H = normalize(L + V);
  float dotTH = dot(T, H);
  float sinTH = sqrt(max(0.0, 1.0 - dotTH * dotTH));
  float dirAtten = smoothstep(-1.0, 0.0, dotTH);
  return dirAtten * pow(sinTH, expPow);
}
` + shader.fragmentShader;

    // Apply base_color_map_strength override, root-to-tip gradient, and 2 grayscale-masked dye layers
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `#include <map_fragment>
      float cbStrandId = 0.5;
      float cbRootTip = 0.5;
      vec2 cbFlowRG = vec2(0.5, 1.0);
      #ifdef USE_UV
        if (uHasFlow > 0.5) {
          vec4 fSample = texture2D(uFlowMap, vUv);
          cbFlowRG = fSample.rg;
          cbStrandId = fSample.b;
          cbRootTip = fSample.a;
        } else {
          cbRootTip = clamp(1.0 - vUv.y, 0.0, 1.0);
        }
        vec3 cbGradCol = mix(uRootColor, uTipColor, cbRootTip);
        diffuseColor.rgb = mix(cbGradCol, diffuseColor.rgb, clamp(uBaseColorMapStrength, 0.0, 1.0));
        float cbDyeMaskA = smoothstep(0.20, 0.85, cbRootTip);
        float cbDyeMaskB = smoothstep(0.52, 0.96, cbRootTip);
        if (uHasDyeMask > 0.5) {
          vec2 dm = texture2D(uDyeMask, vUv).rg;
          cbDyeMaskA = dm.r;
          cbDyeMaskB = dm.g;
        }
        if (uDyeStrengthA > 0.001) {
          float wA = clamp(cbDyeMaskA * uDyeStrengthA, 0.0, 1.0);
          float luma = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
          diffuseColor.rgb = mix(diffuseColor.rgb, uDyeColorA * max(luma * 1.35, 0.15), wA);
        }
        if (uDyeStrengthB > 0.001) {
          float wB = clamp(cbDyeMaskB * uDyeStrengthB, 0.0, 1.0);
          float luma = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
          diffuseColor.rgb = mix(diffuseColor.rgb, uDyeColorB * max(luma * 1.35, 0.15), wB);
        }
      #endif`
    );

    // Per-strand roughness micro-jitter
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <roughnessmap_fragment>',
      `#include <roughnessmap_fragment>
      roughnessFactor = clamp(roughnessFactor + (cbStrandId - 0.5) * 0.14, 0.14, 0.85);`
    );

    // Real scene lighting Marschner / Kajiya-Kay dual-lobe anisotropic specular with UV-derivative cotangent frame
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_fragment_end>',
      `#include <lights_fragment_end>
      {
        vec3 V = normalize(vViewPosition);
        vec3 N = normalize(geometryNormal);
        vec3 baseT = normalize(cross(N, vec3(1.0, 0.0, 0.0)));
        if (length(baseT) < 0.01) baseT = normalize(cross(N, vec3(0.0, 0.0, 1.0)));

        #ifdef USE_UV
          // Real tangent frame from UV derivatives aligned with vUv.y strand growth & perturbed by uFlowMap.rg
          vec3 dPosX = dFdx(-vViewPosition);
          vec3 dPosY = dFdy(-vViewPosition);
          vec2 dUvX = dFdx(vUv);
          vec2 dUvY = dFdy(vUv);
          float detUv = dUvX.x * dUvY.y - dUvX.y * dUvY.x;
          if (abs(detUv) > 1e-6) {
            vec3 rawTU = (dPosX * dUvY.y - dPosY * dUvX.y) / detUv;
            vec3 rawTV = (-dPosX * dUvY.x + dPosY * dUvX.x) / detUv;
            vec3 tanU = rawTU - N * dot(rawTU, N);
            vec3 tanV = rawTV - N * dot(rawTV, N);
            float lU = length(tanU);
            float lV = length(tanV);
            if (lV > 1e-5) {
              tanV /= lV;
              tanU = (lU > 1e-5) ? (tanU / lU) : normalize(cross(N, tanV));
              vec2 flowVec = (uHasFlow > 0.5) ? (cbFlowRG * 2.0 - 1.0) : vec2(0.0, 1.0);
              baseT = normalize(tanU * flowVec.x - tanV * max(0.25, abs(flowVec.y)));
            }
          }
        #endif

        // Per-strand luminance variation so hair reads as multi-strand silk rather than uniform plastic
        float idJitter = 0.90 + 0.20 * cbStrandId;
        reflectedLight.directDiffuse *= idJitter;
        reflectedLight.indirectDiffuse *= idJitter;

        vec3 T1 = normalize(baseT + N * (uPrimaryShift + (cbStrandId - 0.5) * 0.08));
        vec3 T2 = normalize(baseT + N * (uSecondaryShift + (cbStrandId - 0.5) * 0.10));
        vec3 hairTint = mix(mix(uRootColor, uTipColor, cbRootTip), diffuseColor.rgb, 0.65);
        vec3 anisoAccum = vec3(0.0);

        #if NUM_DIR_LIGHTS > 0
          for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
            vec3 L = normalize(directionalLights[i].direction);
            vec3 lCol = directionalLights[i].color;
            float spec1 = moppetKajiyaSpec(T1, V, L, 96.0);
            float spec2 = moppetKajiyaSpec(T2, V, L, 28.0);
            anisoAccum += lCol * (vec3(0.86, 0.85, 0.83) * spec1 * 0.26 + hairTint * spec2 * 0.34);
          }
        #endif

        #if NUM_POINT_LIGHTS > 0
          for (int i = 0; i < NUM_POINT_LIGHTS; i++) {
            vec3 toLight = pointLights[i].position + vViewPosition;
            float dist = length(toLight);
            vec3 L = toLight / max(dist, 1e-4);
            float atten = 1.0 / (1.0 + 0.18 * dist * dist);
            vec3 lCol = pointLights[i].color * atten;
            float spec1 = moppetKajiyaSpec(T1, V, L, 96.0);
            float spec2 = moppetKajiyaSpec(T2, V, L, 28.0);
            anisoAccum += lCol * (vec3(0.86, 0.85, 0.83) * spec1 * 0.24 + hairTint * spec2 * 0.30);
          }
        #endif

        #if NUM_DIR_LIGHTS == 0 && NUM_POINT_LIGHTS == 0
          // View-aligned studio rim fallback strictly when zero scene lights are present
          vec3 fallbackL = normalize(V + vec3(0.0, 0.45, 0.25));
          float fSpec1 = moppetKajiyaSpec(T1, V, fallbackL, 96.0);
          float fSpec2 = moppetKajiyaSpec(T2, V, fallbackL, 28.0);
          anisoAccum += vec3(0.86, 0.85, 0.83) * fSpec1 * 0.22 + hairTint * fSpec2 * 0.28;
        #endif

        reflectedLight.directSpecular += anisoAccum * uAnisoStrength;
      }`
    );
  };

  mat.customProgramCacheKey = () =>
    `moppet_hair_v2_${passKind}_${flowMap ? 1 : 0}_${dyeMaskMap ? 1 : 0}`;
  return mat;
}

function buildLashBrowMaterial(T, orig) {
  return new T.MeshStandardMaterial({
    name: orig.name,
    map: orig.map || null,
    roughness: 0.45,
    metalness: 0.0,
    side: T.DoubleSide,
    alphaHash: true,
    transparent: false,
  });
}

function buildToonMaterial(T, orig, cfg) {
  return new T.MeshToonMaterial({
    name: orig.name,
    color: orig.color ? orig.color.clone() : new T.Color(0xffffff),
    map: orig.map || null,
    normalMap: orig.normalMap || null,
    side: cfg.double_sided ? T.DoubleSide : orig.side,
  });
}

/**
 * Traverse a loaded glTF scene and upgrade any material carrying `userData.moppet`.
 * Returns the count of upgraded materials (0 for non-moppet models).
 */
export async function upgradeMoppetMaterials(T, root, gltfParser = null) {
  let upgraded = 0;
  const twoPassClones = [];
  const tasks = [];

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    const hasAny = mats.some((m) => m && m.userData && m.userData.moppet);
    if (!hasAny) return;

    tasks.push(
      (async () => {
        const nextMats = [];
        let hairFringeMat = null;
        for (const orig of mats) {
          const cfg = orig?.userData?.moppet;
          if (!cfg) {
            nextMats.push(orig);
            continue;
          }
          const aux = {};
          if (cfg.aux_texture_indices) {
            for (const [slot, idx] of Object.entries(cfg.aux_texture_indices)) {
              aux[slot] = await loadEmbeddedAuxTexture(gltfParser, idx, false, T);
            }
          }
          let m = orig;
          if (cfg.shader === 'skin') {
            m = buildSkinMaterial(T, orig, cfg, aux);
          } else if (cfg.shader === 'cornea') {
            m = buildCorneaMaterial(T, orig);
            obj.renderOrder = 3;
          } else if (cfg.shader === 'iris') {
            m = buildIrisMaterial(T, orig, cfg);
            obj.renderOrder = 1;
          } else if (cfg.shader === 'eye_occlusion') {
            m = buildEyeOcclusionMaterial(T, orig, cfg);
            obj.renderOrder = 2;
          } else if (cfg.shader === 'tearline') {
            m = buildTearlineMaterial(T, orig, cfg);
            obj.renderOrder = 4;
          } else if (cfg.shader === 'hair_card') {
            m = buildHairCardMaterial(T, orig, cfg, aux, 'core');
            if (cfg.two_pass_alpha !== false) {
              hairFringeMat = buildHairCardMaterial(T, orig, cfg, aux, 'fringe');
            }
          } else if (cfg.shader === 'eyelash') {
            m = buildLashBrowMaterial(T, orig);
          } else if (cfg.shader === 'eyebrow') {
            if (cfg.use_3d_brows === true) {
              m = buildLashBrowMaterial(T, orig);
            } else {
              // Rely on crisp 4K baked photo brows (zero floating double-layer brow card!)
              m = new T.MeshStandardMaterial({
                name: orig.name,
                transparent: true,
                opacity: 0.0,
                depthWrite: false,
                visible: false,
              });
            }
          } else if (cfg.shader === 'toon') {
            m = buildToonMaterial(T, orig, cfg);
          }
          m.userData = { ...(orig.userData || {}), moppetUpgraded: true };
          nextMats.push(m);
          upgraded++;
        }
        obj.material = Array.isArray(obj.material) ? nextMats : nextMats[0];
        if (hairFringeMat && obj.parent) {
          twoPassClones.push({ src: obj, fringeMat: hairFringeMat });
        }
      })()
    );
  });

  await Promise.all(tasks);

  // Add second feathered fringe pass for two-pass hair cards (shares skeleton & geometry)
  for (const { src, fringeMat } of twoPassClones) {
    const fringe = src.isSkinnedMesh
      ? new T.SkinnedMesh(src.geometry, fringeMat)
      : new T.Mesh(src.geometry, fringeMat);
    fringe.name = `${src.name}__fringe`;
    fringe.position.copy(src.position);
    fringe.quaternion.copy(src.quaternion);
    fringe.scale.copy(src.scale);
    fringe.renderOrder = 5;
    fringe.castShadow = false;
    fringe.userData.moppetFringePass = true;
    if (src.isSkinnedMesh && src.skeleton) {
      fringe.bind(src.skeleton, src.bindMatrix);
    }
    src.parent.add(fringe);
  }

  return upgraded;
}
