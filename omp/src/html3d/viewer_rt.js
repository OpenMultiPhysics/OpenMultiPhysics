/* OpenMultiPhysics HTML 3D Interactive Viewer — MuTracer Path-Tracing Controller
 * Dual-licensed MIT OR Apache-2.0
 *
 * Designed to be concatenated seamlessly with viewer.js inside a single
 * <script type="module"> block (no top-level static import/export statements).
 */

const MUTRACER_URLS = [
  'https://cdn.jsdelivr.net/npm/@meimu/mutracer@0.4.0/dist/mutracer.umd.js',
  'https://unpkg.com/@meimu/mutracer@0.4.0/dist/mutracer.umd.js',
];

let _mutracerLoadPromise = null;

function loadMuTracerScript() {
  if (typeof window !== 'undefined' && window.MuTracer) {
    return Promise.resolve(window.MuTracer);
  }
  if (_mutracerLoadPromise) return _mutracerLoadPromise;

  _mutracerLoadPromise = new Promise((resolve, reject) => {
    let idx = 0;
    const tryNext = () => {
      if (idx >= MUTRACER_URLS.length) {
        _mutracerLoadPromise = null;
        reject(new Error('Unable to load MuTracer from CDN (offline or blocked).'));
        return;
      }
      const url = MUTRACER_URLS[idx++];
      const script = document.createElement('script');
      script.src = url;
      script.async = true;
      script.crossOrigin = 'anonymous';
      script.onload = () => {
        if (window.MuTracer) {
          resolve(window.MuTracer);
        } else {
          tryNext();
        }
      };
      script.onerror = () => {
        script.remove();
        tryNext();
      };
      document.head.appendChild(script);
    };
    tryNext();
  });

  return _mutracerLoadPromise;
}

/**
 * Synthesize a procedural equirectangular studio softbox HDR environment map.
 * Returns a Float32 RGBA THREE.DataTexture (512x256, flipY = false) compatible
 * with both Three.js PMREM and MuTracer EnvironmentLight.
 */
function createStudioSoftboxHDR(THREE, preset = 'studio') {
  const w = 512;
  const h = 256;
  const data = new Float32Array(w * h * 4);
  const darkLab = preset === 'dark_lab';

  const softboxes = darkLab
    ? [
        // Subtle overhead cyan-white key strip
        { az: 0.65, el: 0.85, waz: 0.65, wel: 0.28, col: [2.2, 2.35, 2.6] },
        // Cool rim accent
        { az: -2.1, el: 0.35, waz: 0.45, wel: 0.3, col: [1.1, 1.35, 1.85] },
        // Warm low fill accent
        { az: 2.25, el: 0.25, waz: 0.5, wel: 0.25, col: [0.95, 0.82, 0.7] },
      ]
    : [
        // Large overhead key softbox
        { az: 0.72, el: 0.92, waz: 0.82, wel: 0.36, col: [3.4, 3.32, 3.18] },
        // Cool fill softbox on opposite side
        { az: -1.85, el: 0.42, waz: 0.75, wel: 0.4, col: [1.35, 1.52, 1.82] },
        // Warm rim strip behind/side
        { az: 2.55, el: 0.38, waz: 0.48, wel: 0.24, col: [1.95, 1.72, 1.48] },
        // Overhead soft dome bounce
        { az: 0.0, el: 1.48, waz: 3.15, wel: 0.32, col: [0.75, 0.78, 0.82] },
      ];

  const smoothstep = (edge0, edge1, x) => {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  };

  for (let y = 0; y < h; y++) {
    // flipY = false: row 0 is bottom (-PI/2), row h-1 is zenith (+PI/2)
    const v = (y + 0.5) / h;
    const el = (v - 0.5) * Math.PI;
    const upFactor = Math.max(0, Math.sin(el));
    const downFactor = Math.max(0, -Math.sin(el));

    // Smooth vertical studio cyclorama gradient
    let baseR, baseG, baseB;
    if (darkLab) {
      baseR = 0.04 + 0.08 * upFactor + 0.03 * downFactor;
      baseG = 0.045 + 0.09 * upFactor + 0.032 * downFactor;
      baseB = 0.06 + 0.11 * upFactor + 0.04 * downFactor;
    } else {
      const horizon = Math.exp(-Math.pow(el * 3.5, 2));
      baseR = 0.20 + 0.22 * upFactor + 0.16 * horizon - 0.06 * downFactor;
      baseG = 0.21 + 0.23 * upFactor + 0.16 * horizon - 0.06 * downFactor;
      baseB = 0.23 + 0.25 * upFactor + 0.17 * horizon - 0.05 * downFactor;
    }

    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      const az = (u - 0.5) * Math.PI * 2.0;

      let r = baseR;
      let g = baseG;
      let b = baseB;

      for (let s = 0; s < softboxes.length; s++) {
        const sb = softboxes[s];
        let daz = Math.abs(az - sb.az);
        if (daz > Math.PI) daz = Math.PI * 2.0 - daz;
        const del = Math.abs(el - sb.el);

        const fx = 1.0 - smoothstep(sb.waz * 0.55, sb.waz, daz);
        const fy = 1.0 - smoothstep(sb.wel * 0.55, sb.wel, del);
        const wgt = fx * fy;
        if (wgt > 0) {
          r += sb.col[0] * wgt;
          g += sb.col[1] * wgt;
          b += sb.col[2] * wgt;
        }
      }

      const i = (y * w + x) * 4;
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 1.0;
    }
  }

  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.flipY = false;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Encode RGBA Float32Array (top row first) into standard Radiance RGBE (.hdr) bytes.
 */
function encodeRadianceHDR(width, height, rgbaFloat) {
  const headerStr =
    '#?RADIANCE\n' +
    'SOFTWARE=OpenMultiPhysics HTML3D Viewer\n' +
    'FORMAT=32-bit_rle_rgbe\n' +
    'EXPOSURE=1.0\n\n' +
    `-Y ${height} +X ${width}\n`;

  const enc = new TextEncoder();
  const headerBytes = enc.encode(headerStr);
  const pixelBytes = new Uint8Array(width * height * 4);

  const count = width * height;
  for (let i = 0; i < count; i++) {
    const s = i * 4;
    const r = Math.max(0, Number.isFinite(rgbaFloat[s]) ? rgbaFloat[s] : 0);
    const g = Math.max(0, Number.isFinite(rgbaFloat[s + 1]) ? rgbaFloat[s + 1] : 0);
    const b = Math.max(0, Number.isFinite(rgbaFloat[s + 2]) ? rgbaFloat[s + 2] : 0);
    const maxV = Math.max(r, g, b);
    if (maxV < 1e-32) {
      pixelBytes[s] = 0;
      pixelBytes[s + 1] = 0;
      pixelBytes[s + 2] = 0;
      pixelBytes[s + 3] = 0;
    } else {
      // frexp decomposition: maxV = mantissa * 2^exp with mantissa in [0.5, 1)
      const exp = Math.floor(Math.log2(maxV)) + 1;
      const scale = Math.pow(2.0, -exp) * 256.0;
      pixelBytes[s] = Math.min(255, Math.max(0, Math.floor(r * scale)));
      pixelBytes[s + 1] = Math.min(255, Math.max(0, Math.floor(g * scale)));
      pixelBytes[s + 2] = Math.min(255, Math.max(0, Math.floor(b * scale)));
      pixelBytes[s + 3] = Math.min(255, Math.max(0, exp + 128));
    }
  }

  const out = new Uint8Array(headerBytes.length + pixelBytes.length);
  out.set(headerBytes, 0);
  out.set(pixelBytes, headerBytes.length);
  return new Blob([out], { type: 'image/vnd.radiance' });
}

/**
 * Draw a floating colorbar legend onto a 2D export canvas (bottom-left corner).
 */
function compositeColorbarLegend(ctx, width, height, info, isLight) {
  if (!info || !info.evalRgb) return;
  const scale = Math.max(1, Math.min(2.2, width / 1280));
  const pad = Math.round(14 * scale);
  const boxW = Math.round(260 * scale);
  const boxH = Math.round(62 * scale);
  const x0 = Math.round(20 * scale);
  const y0 = height - boxH - Math.round(20 * scale);

  ctx.save();
  ctx.fillStyle = isLight ? 'rgba(248, 250, 253, 0.90)' : 'rgba(18, 22, 30, 0.86)';
  ctx.strokeStyle = isLight ? 'rgba(15, 23, 42, 0.18)' : 'rgba(255, 255, 255, 0.18)';
  ctx.lineWidth = Math.max(1, scale);
  ctx.beginPath();
  ctx.roundRect(x0, y0, boxW, boxH, Math.round(8 * scale));
  ctx.fill();
  ctx.stroke();

  const fontSize = Math.round(12 * scale);
  ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
  ctx.fillStyle = isLight ? '#151b26' : '#e6ebf4';
  const titleText = info.unit ? `${info.label} [${info.unit}]` : info.label;
  ctx.fillText(titleText, x0 + pad, y0 + Math.round(19 * scale));

  const barX = x0 + pad;
  const barY = y0 + Math.round(26 * scale);
  const barW = boxW - pad * 2;
  const barH = Math.round(12 * scale);
  const grad = ctx.createLinearGradient(barX, 0, barX + barW, 0);
  const steps = 16;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const rgb = info.evalRgb(t);
    grad.addColorStop(t, `rgb(${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(barX, barY, barW, barH);
  ctx.strokeStyle = isLight ? 'rgba(15,23,42,0.2)' : 'rgba(255,255,255,0.2)';
  ctx.strokeRect(barX, barY, barW, barH);

  const tickSize = Math.round(10.5 * scale);
  ctx.font = `${tickSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.fillStyle = isLight ? '#4c586e' : '#a3b0c4';
  const fmt = info.formatVal || ((v) => Number(v).toPrecision(3));
  const loStr = fmt(info.min);
  const midStr = fmt(0.5 * (info.min + info.max));
  const hiStr = fmt(info.max);

  ctx.textAlign = 'left';
  ctx.fillText(loStr, barX, y0 + boxH - Math.round(8 * scale));
  ctx.textAlign = 'center';
  ctx.fillText(midStr, barX + barW * 0.5, y0 + boxH - Math.round(8 * scale));
  ctx.textAlign = 'right';
  ctx.fillText(hiStr, barX + barW, y0 + boxH - Math.round(8 * scale));
  ctx.restore();
}

/**
 * Create the interactive MuTracer path-tracing controller bound to the Three.js scene.
 */
function createMuTracerController(THREE, opts) {
  const {
    scene,
    camera,
    controls,
    rtCanvas,
    getTheme,
    getBoundsYMin,
    getSceneSpan,
    getThemeBgColor,
    onStatus,
    onUnlitModeChange,
  } = opts;

  const state = {
    active: false,
    initializing: false,
    ready: false,
    backend: 'pending',
    samples: 0,
    maxSamples: 256,
    bounces: 4,
    denoiser: 'jnlm', // 'jnlm' | 'oidn_small' | 'oidn_standard' | 'off'
    colorMode: 'data', // 'data' | 'cinematic' | 'unlit'
    envPreset: 'studio', // 'studio' | 'sky_noon' | 'sky_golden' | 'dark_lab'
    exposure: 1.0,
    shadowCatcher: true,
    status: 'idle',
    error: null,
  };

  let MuTracer = null;
  let engine = null;
  let sync = null;
  let loop = null;
  let studioTex = null;
  let darkLabTex = null;
  let skyObj = null;
  let shadowPlane = null;
  let savedRasterEnv = null;
  let savedRasterBg = null;
  let needsSync = false;

  function emitStatus() {
    if (onStatus) {
      onStatus({
        active: state.active,
        ready: state.ready,
        initializing: state.initializing,
        backend: state.backend,
        samples: state.samples,
        maxSamples: state.maxSamples,
        status: state.status,
        error: state.error,
      });
    }
  }

  function ensureShadowCatcher() {
    if (!shadowPlane) {
      const span = Math.max(1e-3, getSceneSpan ? getSceneSpan() : 2.0);
      const geom = new THREE.PlaneGeometry(span * 14, span * 14);
      geom.rotateX(-Math.PI / 2);
      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.9,
        metalness: 0.0,
      });
      mat.userData.mutracerShadowCatcher = true;
      shadowPlane = new THREE.Mesh(geom, mat);
      shadowPlane.name = '__omp_shadow_catcher';
      shadowPlane.visible = false;
      shadowPlane.userData._ompInternal = true;
      scene.add(shadowPlane);
    }
    const yMin = getBoundsYMin ? getBoundsYMin() : 0;
    const span = Math.max(1e-3, getSceneSpan ? getSceneSpan() : 2.0);
    shadowPlane.position.set(0, yMin - span * 0.002, 0);
    shadowPlane.visible = state.active && state.shadowCatcher;
  }

  function denoiserOptions(kind) {
    if (kind === 'jnlm') {
      return { type: 'jnlm', schedule: 'progressive' };
    }
    if (kind === 'oidn_small') {
      return { type: 'oidn', model: 'small', schedule: 'progressive' };
    }
    if (kind === 'oidn_standard') {
      return { type: 'oidn', model: 'standard', schedule: 'progressive' };
    }
    return null;
  }

  function applyEnvironmentToScene() {
    if (!state.active) return;
    if (!studioTex) studioTex = createStudioSoftboxHDR(THREE, 'studio');
    if (!darkLabTex) darkLabTex = createStudioSoftboxHDR(THREE, 'dark_lab');

    if (state.envPreset === 'sky_noon' || state.envPreset === 'sky_golden') {
      scene.environment = null;
      scene.background = null;
      if (MuTracer && MuTracer.ProceduralSky) {
        if (!skyObj) {
          skyObj = new MuTracer.ProceduralSky({
            resolution: [1024, 512],
            time: state.envPreset === 'sky_noon' ? 12.5 : 17.5,
          });
        } else {
          skyObj.time = state.envPreset === 'sky_noon' ? 12.5 : 17.5;
        }
      }
    } else if (state.envPreset === 'dark_lab') {
      scene.environment = darkLabTex;
      scene.environmentIntensity = 1.0;
      scene.background = new THREE.Color(0x0c0f15);
    } else {
      // Studio softbox HDR with theme-aware studio backdrop
      scene.environment = studioTex;
      scene.environmentIntensity = 1.0;
      scene.background = getThemeBgColor ? getThemeBgColor() : new THREE.Color(0x181d27);
    }
  }

  function rebuildSync() {
    if (!engine || !MuTracer) return;
    if (sync) {
      if (loop) loop.removeSync(sync);
      sync.dispose();
      sync = null;
    }
    const useSky =
      (state.envPreset === 'sky_noon' || state.envPreset === 'sky_golden') && skyObj;
    const syncOpts = {
      scene,
      camera,
      controls,
      updateControls: false,
    };
    if (useSky) {
      syncOpts.environment = skyObj;
    }
    sync = new MuTracer.THREESync(engine, syncOpts);
    if (loop) {
      loop.addSync(sync);
    }
    needsSync = true;
  }

  function applyDisplaySettings() {
    if (!engine) return;
    engine.display.toneMapping = state.colorMode === 'cinematic' ? 'agx' : 'linear';
    engine.display.toneMappingExposure = state.exposure;
    if (loop && loop.final) {
      loop.final.maxSamples = state.maxSamples;
      loop.final.bounces = state.bounces;
    }
  }

  async function applyDenoiser(kind) {
    state.denoiser = kind;
    if (!loop || !loop.final) return;
    const isWebGpu = engine && engine.backend === 'webgpu';
    if ((kind === 'oidn_small' || kind === 'oidn_standard') && !isWebGpu) {
      state.status = 'OIDN requires WebGPU; using JNLM';
      state.denoiser = 'jnlm';
      emitStatus();
      try {
        await loop.final.setDenoiser(denoiserOptions('jnlm'));
      } catch (_) {
        // ignore
      }
      return;
    }
    try {
      await loop.final.setDenoiser(denoiserOptions(kind));
    } catch (err) {
      if (kind !== 'jnlm') {
        state.denoiser = 'jnlm';
        state.status = 'OIDN unavailable; fallback JNLM';
        emitStatus();
        try {
          await loop.final.setDenoiser(denoiserOptions('jnlm'));
        } catch (_) {
          // ignore
        }
      }
    }
  }

  async function initEngineIfNeeded() {
    if (state.ready && engine) return true;
    if (state.initializing) return false;
    state.initializing = true;
    state.error = null;
    state.status = 'loading MuTracer…';
    emitStatus();

    try {
      MuTracer = await loadMuTracerScript();
      state.status = 'initializing GPU…';
      emitStatus();

      engine = new MuTracer.Engine({ canvas: rtCanvas });
      engine.on('error', (err) => {
        state.error = err ? String(err.message || err) : 'MuTracer error';
        state.status = 'error';
        emitStatus();
      });
      engine.on('progress', (ev) => {
        if (ev && ev.stage) {
          state.status = `${ev.stage} ${Math.round((ev.progress || 0) * 100)}%`;
          emitStatus();
        }
      });

      await engine.init();
      state.backend = engine.backend === 'webgpu' ? 'WebGPU' : 'WebGL 2';

      applyEnvironmentToScene();
      ensureShadowCatcher();

      const useSky =
        (state.envPreset === 'sky_noon' || state.envPreset === 'sky_golden') && skyObj;
      const syncOpts = { scene, camera, controls, updateControls: false };
      if (useSky) syncOpts.environment = skyObj;
      sync = new MuTracer.THREESync(engine, syncOpts);

      loop = new MuTracer.RenderLoop(engine, {
        sync,
        final: {
          maxSamples: state.maxSamples,
          bounces: state.bounces,
          denoiser: denoiserOptions(state.denoiser),
        },
      });

      loop.on('status', (ev) => {
        state.status = ev.status || state.status;
        emitStatus();
      });
      loop.on('sample', (ev) => {
        state.samples = ev.samples || 0;
        emitStatus();
      });

      applyDisplaySettings();
      resize();
      state.ready = true;
      state.initializing = false;
      state.status = 'converging';
      emitStatus();
      return true;
    } catch (err) {
      state.initializing = false;
      state.active = false;
      state.error = String(err && err.message ? err.message : err);
      state.status = 'unavailable';
      rtCanvas.classList.remove('visible');
      emitStatus();
      return false;
    }
  }

  async function setActive(on) {
    if (on === state.active) return state.active;
    if (on) {
      savedRasterEnv = scene.environment;
      savedRasterBg = scene.background;
      state.active = true;
      rtCanvas.classList.add('visible');
      if (onUnlitModeChange) onUnlitModeChange(state.colorMode === 'unlit');
      const ok = await initEngineIfNeeded();
      if (!ok) {
        scene.environment = savedRasterEnv;
        scene.background = savedRasterBg;
        if (shadowPlane) shadowPlane.visible = false;
        if (onUnlitModeChange) onUnlitModeChange(false);
        return false;
      }
      applyEnvironmentToScene();
      ensureShadowCatcher();
      applyDisplaySettings();
      resize();
      if (loop && loop.final) {
        loop.final.restart();
      }
      state.samples = 0;
      needsSync = true;
      emitStatus();
      return true;
    } else {
      state.active = false;
      rtCanvas.classList.remove('visible');
      if (shadowPlane) shadowPlane.visible = false;
      if (onUnlitModeChange) onUnlitModeChange(false);
      scene.environment = savedRasterEnv;
      scene.background = savedRasterBg;
      state.status = 'idle';
      emitStatus();
      return false;
    }
  }

  function resize() {
    if (!engine || !rtCanvas) return;
    const parent = rtCanvas.parentElement;
    if (!parent) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(parent.clientWidth * dpr));
    const h = Math.max(1, Math.floor(parent.clientHeight * dpr));
    if (rtCanvas.width !== w || rtCanvas.height !== h) {
      engine.display.setSize(w, h);
    }
  }

  function tick() {
    if (!state.active || !state.ready || !loop) return;
    if (needsSync && sync && engine) {
      needsSync = false;
    }
    try {
      loop.tick();
      if (loop.final) {
        const s = loop.final.samples || 0;
        if (s !== state.samples) {
          state.samples = s;
          emitStatus();
        }
      }
    } catch (err) {
      state.error = String(err && err.message ? err.message : err);
      state.status = 'error';
      emitStatus();
    }
  }

  function markDirty() {
    needsSync = true;
    if (state.active && state.ready && loop && loop.final) {
      state.samples = 0;
    }
  }

  function setColorMode(mode) {
    state.colorMode = mode;
    if (onUnlitModeChange && state.active) {
      onUnlitModeChange(mode === 'unlit');
    }
    applyDisplaySettings();
    markDirty();
    if (state.active && loop && loop.final) {
      loop.final.restart();
    }
  }

  function setEnvPreset(preset) {
    state.envPreset = preset;
    if (!state.active) return;
    applyEnvironmentToScene();
    rebuildSync();
    if (loop && loop.final) loop.final.restart();
    state.samples = 0;
    emitStatus();
  }

  function setMaxSamples(spp) {
    state.maxSamples = Math.max(8, Math.min(4096, Math.round(spp)));
    if (loop && loop.final) loop.final.maxSamples = state.maxSamples;
    emitStatus();
  }

  function setBounces(b) {
    state.bounces = Math.max(1, Math.min(12, Math.round(b)));
    if (loop && loop.final) loop.final.bounces = state.bounces;
    state.samples = 0;
    emitStatus();
  }

  function setExposure(v) {
    state.exposure = Math.max(0.1, Math.min(4.0, Number(v) || 1.0));
    if (engine) {
      engine.display.toneMappingExposure = state.exposure;
      if (loop && loop.final) engine.display.present(loop.final);
    }
  }

  function setShadowCatcher(enabled) {
    state.shadowCatcher = !!enabled;
    ensureShadowCatcher();
    if (state.active && loop && loop.final) {
      loop.final.restart();
      state.samples = 0;
      emitStatus();
    }
  }

  function onThemeChange() {
    if (state.active && state.envPreset === 'studio') {
      applyEnvironmentToScene();
      if (loop && loop.final) loop.final.restart();
    }
  }

  /**
   * Offscreen high-resolution ray-traced PNG export with optional colorbar legend.
   */
  async function exportPng(exportOpts) {
    const {
      width,
      height,
      samples = state.maxSamples,
      includeColorbar = true,
      colorbarInfo = null,
      onProgress = null,
      signal = undefined,
    } = exportOpts || {};

    const wasActive = state.active;
    if (!wasActive) {
      const ok = await setActive(true);
      if (!ok) throw new Error('MuTracer failed to initialize for ray-traced export.');
    }

    const outW = Math.max(64, Math.round(width || rtCanvas.width || 1920));
    const outH = Math.max(64, Math.round(height || rtCanvas.height || 1080));

    // Synchronize current scene & camera into engine
    const prevAspect = camera.aspect;
    camera.aspect = outW / outH;
    camera.updateProjectionMatrix();
    sync.update();
    engine.update();

    const denoiseOpt =
      state.denoiser === 'off'
        ? null
        : state.denoiser === 'jnlm'
          ? { type: 'jnlm', schedule: 'converged' }
          : engine.backend === 'webgpu'
            ? {
                type: 'oidn',
                model: state.denoiser === 'oidn_small' ? 'small' : 'standard',
                schedule: 'converged',
              }
            : { type: 'jnlm', schedule: 'converged' };

    const offRender = new MuTracer.Render(engine, {
      width: outW,
      height: outH,
      maxSamples: samples,
      bounces: state.bounces,
      denoiser: denoiseOpt,
    });

    try {
      await offRender.converge({
        samples,
        samplesPerBatch: 4,
        onProgress,
        signal,
      });

      const rawBlob = await engine.display.toBlob(offRender, { type: 'image/png' });
      if (!includeColorbar || !colorbarInfo) {
        return rawBlob;
      }

      // Composite colorbar onto 2D canvas
      const bmp = await createImageBitmap(rawBlob);
      const c = document.createElement('canvas');
      c.width = outW;
      c.height = outH;
      const ctx = c.getContext('2d');
      ctx.drawImage(bmp, 0, 0, outW, outH);
      bmp.close();
      compositeColorbarLegend(ctx, outW, outH, colorbarInfo, getTheme && getTheme() === 'light');

      return await new Promise((resolve, reject) => {
        c.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encode failed'))), 'image/png');
      });
    } finally {
      offRender.dispose();
      camera.aspect = prevAspect;
      camera.updateProjectionMatrix();
      if (!wasActive) {
        await setActive(false);
      } else {
        sync.update();
        engine.update();
      }
    }
  }

  /**
   * Export raw linear HDR buffer as a Radiance RGBE (.hdr) file.
   */
  async function exportHdr(exportOpts) {
    const {
      width,
      height,
      samples = Math.max(32, Math.min(state.maxSamples, 128)),
      onProgress = null,
      signal = undefined,
    } = exportOpts || {};

    const wasActive = state.active;
    if (!wasActive) {
      const ok = await setActive(true);
      if (!ok) throw new Error('MuTracer failed to initialize for HDR export.');
    }

    const outW = Math.max(64, Math.round(width || rtCanvas.width || 1280));
    const outH = Math.max(64, Math.round(height || rtCanvas.height || 720));

    const prevAspect = camera.aspect;
    camera.aspect = outW / outH;
    camera.updateProjectionMatrix();
    sync.update();
    engine.update();

    const offRender = new MuTracer.Render(engine, {
      width: outW,
      height: outH,
      maxSamples: samples,
      bounces: state.bounces,
      denoiser: null,
    });

    try {
      await offRender.converge({
        samples,
        samplesPerBatch: 4,
        onProgress,
        signal,
      });
      const px = await offRender.readPixels('hdr');
      return encodeRadianceHDR(px.width, px.height, px.data);
    } finally {
      offRender.dispose();
      camera.aspect = prevAspect;
      camera.updateProjectionMatrix();
      if (!wasActive) {
        await setActive(false);
      } else {
        sync.update();
        engine.update();
      }
    }
  }

  function dispose() {
    if (loop) {
      loop.dispose();
      loop = null;
    }
    if (sync) {
      sync.dispose();
      sync = null;
    }
    if (engine) {
      engine.dispose();
      engine = null;
    }
    if (studioTex) {
      studioTex.dispose();
      studioTex = null;
    }
    if (darkLabTex) {
      darkLabTex.dispose();
      darkLabTex = null;
    }
    if (shadowPlane) {
      shadowPlane.geometry.dispose();
      shadowPlane.material.dispose();
      scene.remove(shadowPlane);
      shadowPlane = null;
    }
    state.ready = false;
    state.active = false;
  }

  return {
    state,
    setActive,
    resize,
    tick,
    markDirty,
    setColorMode,
    setEnvPreset,
    setMaxSamples,
    setBounces,
    setExposure,
    setShadowCatcher,
    applyDenoiser,
    onThemeChange,
    exportPng,
    exportHdr,
    dispose,
  };
}

if (typeof window !== 'undefined') {
  window.__OMP_RT = {
    loadMuTracerScript,
    createStudioSoftboxHDR,
    encodeRadianceHDR,
    compositeColorbarLegend,
    createMuTracerController,
  };
}
