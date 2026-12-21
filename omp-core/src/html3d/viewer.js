/* OpenMultiPhysics HTML 3D Interactive & Ray-Traced Viewer
 * Dual-licensed MIT OR Apache-2.0
 *
 * Self-contained ES module viewer supporting all OMP3D v1 assets and result
 * quantities, interactive MuTracer path tracing, PNG/HDR export, and an
 * offline zero-CDN WebGL2 fallback.
 */

// ═══════════════════════════════════════════════════════════════════════════
// 1. Binary Payload & Manifest Decoding
// ═══════════════════════════════════════════════════════════════════════════

function readJsonScript(id, fallback = null) {
  const el = document.getElementById(id);
  if (!el || !el.textContent || !el.textContent.trim()) return fallback;
  try {
    return JSON.parse(el.textContent);
  } catch (err) {
    console.error(`[OMP3D] Failed to parse #${id}:`, err);
    return fallback;
  }
}

async function decodeBinaryPayload() {
  const el = document.getElementById('omp-bin');
  if (!el || !el.textContent) return new ArrayBuffer(0);
  const b64 = el.textContent.replace(/\s+/g, '');
  if (!b64.length) return new ArrayBuffer(0);

  const rawStr = atob(b64);
  const compressed = new Uint8Array(rawStr.length);
  for (let i = 0; i < rawStr.length; i++) {
    compressed[i] = rawStr.charCodeAt(i);
  }

  // Detect gzip magic bytes 0x1f 0x8b
  if (compressed.length >= 2 && compressed[0] === 0x1f && compressed[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error(
        'This browser does not support DecompressionStream("gzip"). Please open this file in a modern Chromium, Firefox, or Safari browser.'
      );
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([compressed]).stream().pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }
  return compressed.buffer;
}

class BinStore {
  constructor(buffer) {
    this.buffer = buffer || new ArrayBuffer(0);
    this.view = new DataView(this.buffer);
    this.cache = new WeakMap();
  }

  /**
   * Decode a BinRef `{ o, n, t, lo?, hi? }` into a typed array.
   * Results are cached per BinRef object to keep per-frame access O(1).
   */
  read(ref) {
    if (!ref) return null;
    if (ArrayBuffer.isView(ref)) return ref;
    if (Array.isArray(ref)) return Float32Array.from(ref);
    if (typeof ref !== 'object' || ref.o === undefined || !ref.n) return null;

    const cached = this.cache.get(ref);
    if (cached) return cached;

    const { o, n, t } = ref;
    let arr = null;
    if (t === 'f32') {
      if ((o & 3) === 0) {
        arr = new Float32Array(this.buffer, o, n);
      } else {
        arr = new Float32Array(n);
        for (let i = 0; i < n; i++) arr[i] = this.view.getFloat32(o + i * 4, true);
      }
    } else if (t === 'u32') {
      if ((o & 3) === 0) {
        arr = new Uint32Array(this.buffer, o, n);
      } else {
        arr = new Uint32Array(n);
        for (let i = 0; i < n; i++) arr[i] = this.view.getUint32(o + i * 4, true);
      }
    } else if (t === 'u16') {
      if ((o & 1) === 0) {
        arr = new Uint16Array(this.buffer, o, n);
      } else {
        arr = new Uint16Array(n);
        for (let i = 0; i < n; i++) arr[i] = this.view.getUint16(o + i * 2, true);
      }
    } else if (t === 'u8') {
      arr = new Uint8Array(this.buffer, o, n);
    } else if (t === 'u16q') {
      const lo = Number.isFinite(ref.lo) ? ref.lo : 0;
      const hi = Number.isFinite(ref.hi) ? ref.hi : 1;
      const span = hi - lo;
      arr = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const q = this.view.getUint16(o + i * 2, true);
        arr[i] = lo + (q / 65535.0) * span;
      }
    } else {
      arr = new Float32Array(0);
    }

    this.cache.set(ref, arr);
    return arr;
  }

  /**
   * Read frame `fi` from either an array of BinRefs or a single flat BinRef
   * packed with `stride` items per frame.
   */
  readFrame(source, fi, stride) {
    if (!source) return null;
    if (Array.isArray(source)) {
      if (!source.length) return null;
      const idx = Math.max(0, Math.min(source.length - 1, fi));
      return this.read(source[idx]);
    }
    const flat = this.read(source);
    if (!flat) return null;
    if (!stride || flat.length <= stride) return flat;
    const nFrames = Math.floor(flat.length / stride);
    if (nFrames <= 1) return flat;
    const idx = Math.max(0, Math.min(nFrames - 1, fi));
    return flat.subarray(idx * stride, (idx + 1) * stride);
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. OMP Colormaps (exact match with omp/src/render/scene.rs & wbm/src/render.rs)
// ═══════════════════════════════════════════════════════════════════════════

const COLORMAP_STOPS = {
  default: [
    [0.19, 0.25, 0.75],
    [0.15, 0.65, 0.85],
    [0.35, 0.80, 0.35],
    [0.95, 0.80, 0.20],
    [0.85, 0.20, 0.15],
  ],
  viridis: [
    [0.267, 0.005, 0.329],
    [0.283, 0.141, 0.458],
    [0.254, 0.265, 0.530],
    [0.207, 0.372, 0.553],
    [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518],
    [0.267, 0.749, 0.441],
    [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.150],
    [0.993, 0.906, 0.144],
  ],
  turbo: [
    [0.190, 0.072, 0.232],
    [0.276, 0.384, 0.843],
    [0.157, 0.672, 0.973],
    [0.098, 0.886, 0.718],
    [0.420, 0.990, 0.332],
    [0.776, 0.937, 0.208],
    [0.988, 0.733, 0.227],
    [0.957, 0.420, 0.110],
    [0.796, 0.165, 0.016],
    [0.480, 0.016, 0.010],
  ],
  diverging: [
    [0.019, 0.188, 0.380],
    [0.129, 0.400, 0.674],
    [0.403, 0.662, 0.811],
    [0.819, 0.898, 0.941],
    [0.968, 0.968, 0.968],
    [0.992, 0.858, 0.780],
    [0.956, 0.647, 0.509],
    [0.839, 0.376, 0.301],
    [0.403, 0.000, 0.121],
  ],
  phase: [
    [0.85, 0.20, 0.35],
    [0.90, 0.60, 0.15],
    [0.55, 0.80, 0.20],
    [0.15, 0.70, 0.60],
    [0.25, 0.45, 0.90],
    [0.65, 0.30, 0.85],
    [0.85, 0.20, 0.35],
  ],
};

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function evalColormapSrgb(name, t, out = [0, 0, 0]) {
  const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.viridis;
  const u = Number.isFinite(t) ? Math.max(0, Math.min(1, t)) : 0;
  const x = u * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  out[0] = a[0] + (b[0] - a[0]) * f;
  out[1] = a[1] + (b[1] - a[1]) * f;
  out[2] = a[2] + (b[2] - a[2]) * f;
  return out;
}

function evalColormapLinear(name, t, out = [0, 0, 0]) {
  evalColormapSrgb(name, t, out);
  out[0] = srgbToLinear(out[0]);
  out[1] = srgbToLinear(out[1]);
  out[2] = srgbToLinear(out[2]);
  return out;
}

function colormapCssGradient(name) {
  const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.viridis;
  const parts = [];
  for (let i = 0; i < stops.length; i++) {
    const pct = ((i / (stops.length - 1)) * 100).toFixed(1);
    const c = stops[i];
    parts.push(`rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)}) ${pct}%`);
  }
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

function fmtNum(v) {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e4 || a < 1e-2) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

function computeMinMax(arr, signed = false) {
  let lo = Infinity;
  let hi = -Infinity;
  if (arr) {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (signed) {
    const m = Math.max(Math.abs(lo), Math.abs(hi), 1e-12);
    return [-m, m];
  }
  if (hi - lo < 1e-12) return [lo, lo + 1e-12];
  return [lo, hi];
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. Scientific Visualization Geometry Helpers
// ═══════════════════════════════════════════════════════════════════════════

// Exact 6-tetrahedra cube decomposition (shared diagonal 0-6) for watertight isosurfaces
const CUBE_TETS = [
  [0, 5, 1, 6],
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
];

/**
 * Extract triangles from a single tetrahedron at isovalue `iso`.
 * Pushes vertex positions and optional color scalar values into `outPos` / `outCol`.
 */
function marchOneTet(p0, p1, p2, p3, s0, s1, s2, s3, c0, c1, c2, c3, iso, outPos, outCol) {
  const pts = [p0, p1, p2, p3];
  const sv = [s0, s1, s2, s3];
  const cv = [c0, c1, c2, c3];
  const above = [];
  const below = [];
  for (let i = 0; i < 4; i++) {
    if (sv[i] >= iso) above.push(i);
    else below.push(i);
  }
  if (above.length === 0 || below.length === 0) return;

  const interp = (ia, ib) => {
    const da = sv[ia] - iso;
    const db = sv[ib] - iso;
    const denom = da - db;
    const t = Math.abs(denom) > 1e-15 ? Math.max(0, Math.min(1, da / denom)) : 0.5;
    const a = pts[ia];
    const b = pts[ib];
    return {
      x: a[0] + (b[0] - a[0]) * t,
      y: a[1] + (b[1] - a[1]) * t,
      z: a[2] + (b[2] - a[2]) * t,
      c: cv[ia] + (cv[ib] - cv[ia]) * t,
    };
  };

  const pushTri = (u, v, w) => {
    outPos.push(u.x, u.y, u.z, v.x, v.y, v.z, w.x, w.y, w.z);
    if (outCol) outCol.push(u.c, v.c, w.c);
  };

  if (above.length === 1) {
    const a = above[0];
    const q0 = interp(a, below[0]);
    const q1 = interp(a, below[1]);
    const q2 = interp(a, below[2]);
    pushTri(q0, q1, q2);
  } else if (below.length === 1) {
    const b = below[0];
    const q0 = interp(above[0], b);
    const q1 = interp(above[1], b);
    const q2 = interp(above[2], b);
    pushTri(q0, q2, q1);
  } else {
    // 2 above, 2 below -> quad split into 2 triangles
    const a0 = above[0], a1 = above[1];
    const b0 = below[0], b1 = below[1];
    const p00 = interp(a0, b0);
    const p01 = interp(a0, b1);
    const p11 = interp(a1, b1);
    const p10 = interp(a1, b0);
    pushTri(p00, p01, p11);
    pushTri(p00, p11, p10);
  }
}

/**
 * Marching-tetrahedra isosurface on a structured 3D regular grid (nx x ny x nz).
 */
function buildVolumeIsosurface(nx, ny, nz, lo, size, isoField, colorField, solidMask, isoVal) {
  const outPos = [];
  const outCol = [];
  if (nx < 2 || ny < 2 || nz < 2 || !isoField) return { pos: new Float32Array(0), col: new Float32Array(0) };

  const dx = size[0] / Math.max(1, nx - 1);
  const dy = size[1] / Math.max(1, ny - 1);
  const dz = size[2] / Math.max(1, nz - 1);
  const idx = (i, j, k) => (k * ny + j) * nx + i;

  const corners = new Array(8);
  const cIso = new Float32Array(8);
  const cCol = new Float32Array(8);

  // Adaptive stride if grid is huge to stay responsive interactively
  const totalCells = (nx - 1) * (ny - 1) * (nz - 1);
  const step = totalCells > 180000 ? 2 : 1;

  for (let k = 0; k < nz - step; k += step) {
    const z0 = lo[2] + k * dz;
    const z1 = lo[2] + (k + step) * dz;
    for (let j = 0; j < ny - step; j += step) {
      const y0 = lo[1] + j * dy;
      const y1 = lo[1] + (j + step) * dy;
      for (let i = 0; i < nx - step; i += step) {
        const ids = [
          idx(i, j, k),
          idx(i + step, j, k),
          idx(i + step, j + step, k),
          idx(i, j + step, k),
          idx(i, j, k + step),
          idx(i + step, j, k + step),
          idx(i + step, j + step, k + step),
          idx(i, j + step, k + step),
        ];

        let anySolid = false;
        let minS = Infinity;
        let maxS = -Infinity;
        for (let c = 0; c < 8; c++) {
          const id = ids[c];
          if (solidMask && solidMask[id] > 0) {
            anySolid = true;
            break;
          }
          const s = isoField[id];
          if (!Number.isFinite(s)) {
            anySolid = true;
            break;
          }
          cIso[c] = s;
          cCol[c] = colorField ? colorField[id] : s;
          if (s < minS) minS = s;
          if (s > maxS) maxS = s;
        }
        if (anySolid || isoVal < minS || isoVal > maxS) continue;

        const x0 = lo[0] + i * dx;
        const x1 = lo[0] + (i + step) * dx;
        corners[0] = [x0, y0, z0];
        corners[1] = [x1, y0, z0];
        corners[2] = [x1, y1, z0];
        corners[3] = [x0, y1, z0];
        corners[4] = [x0, y0, z1];
        corners[5] = [x1, y0, z1];
        corners[6] = [x1, y1, z1];
        corners[7] = [x0, y1, z1];

        for (let t = 0; t < 6; t++) {
          const tet = CUBE_TETS[t];
          marchOneTet(
            corners[tet[0]], corners[tet[1]], corners[tet[2]], corners[tet[3]],
            cIso[tet[0]], cIso[tet[1]], cIso[tet[2]], cIso[tet[3]],
            cCol[tet[0]], cCol[tet[1]], cCol[tet[2]], cCol[tet[3]],
            isoVal, outPos, outCol
          );
        }
      }
    }
  }

  return { pos: new Float32Array(outPos), col: new Float32Array(outCol) };
}

/**
 * Slice a tetrahedral mesh along axis (0=X, 1=Y, 2=Z) at coordinate `coord`.
 */
function buildTetPlaneSlice(verts, tets, tetScalars, axis, coord, skipMask = null) {
  const outPos = [];
  const outVal = [];
  const nTets = Math.floor(tets.length / 4);
  const p = [null, null, null, null];
  const d = [0, 0, 0, 0];

  for (let t = 0; t < nTets; t++) {
    if (skipMask && skipMask[t]) continue;
    const base = t * 4;
    let minD = Infinity;
    let maxD = -Infinity;
    for (let k = 0; k < 4; k++) {
      const vi = tets[base + k] * 3;
      const vx = verts[vi], vy = verts[vi + 1], vz = verts[vi + 2];
      p[k] = [vx, vy, vz];
      const dv = (axis === 0 ? vx : axis === 1 ? vy : vz) - coord;
      d[k] = dv;
      if (dv < minD) minD = dv;
      if (dv > maxD) maxD = dv;
    }
    if (minD > 0 || maxD < 0) continue;
    const val = tetScalars ? tetScalars[t] : 0;
    marchOneTet(p[0], p[1], p[2], p[3], d[0], d[1], d[2], d[3], val, val, val, val, 0, outPos, outVal);
  }
  return { pos: new Float32Array(outPos), val: new Float32Array(outVal) };
}

/**
 * Marching-tetrahedra isosurface on a tet mesh (averages element scalars to vertices first).
 */
function buildTetIsosurface(verts, tets, tetScalars, isoVal, skipMask = null) {
  const nVerts = Math.floor(verts.length / 3);
  const vSum = new Float32Array(nVerts);
  const vCnt = new Uint32Array(nVerts);
  const nTets = Math.floor(tets.length / 4);

  for (let t = 0; t < nTets; t++) {
    if (skipMask && skipMask[t]) continue;
    const s = tetScalars[t];
    if (!Number.isFinite(s)) continue;
    const base = t * 4;
    for (let k = 0; k < 4; k++) {
      const vi = tets[base + k];
      vSum[vi] += s;
      vCnt[vi] += 1;
    }
  }
  const vScal = new Float32Array(nVerts);
  for (let i = 0; i < nVerts; i++) {
    vScal[i] = vCnt[i] > 0 ? vSum[i] / vCnt[i] : 0;
  }

  const outPos = [];
  const outCol = [];
  for (let t = 0; t < nTets; t++) {
    if (skipMask && skipMask[t]) continue;
    const base = t * 4;
    const i0 = tets[base], i1 = tets[base + 1], i2 = tets[base + 2], i3 = tets[base + 3];
    const s0 = vScal[i0], s1 = vScal[i1], s2 = vScal[i2], s3 = vScal[i3];
    const lo = Math.min(s0, s1, s2, s3);
    const hi = Math.max(s0, s1, s2, s3);
    if (isoVal < lo || isoVal > hi) continue;
    marchOneTet(
      [verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2]],
      [verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2]],
      [verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2]],
      [verts[i3 * 3], verts[i3 * 3 + 1], verts[i3 * 3 + 2]],
      s0, s1, s2, s3, s0, s1, s2, s3, isoVal, outPos, outCol
    );
  }
  return { pos: new Float32Array(outPos), val: new Float32Array(outCol) };
}

/**
 * Marching-triangles iso-contours on a 2D triangle mesh mapped to 3D via `toWorld(u, v)`.
 */
function buildTriIsoContours(nodes2d, tris, nodeVals, levels, toWorld) {
  const segs = [];
  const nTris = Math.floor(tris.length / 3);
  for (let l = 0; l < levels.length; l++) {
    const iso = levels[l];
    for (let t = 0; t < nTris; t++) {
      const i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
      const v0 = nodeVals[i0], v1 = nodeVals[i1], v2 = nodeVals[i2];
      const lo = Math.min(v0, v1, v2);
      const hi = Math.max(v0, v1, v2);
      if (iso <= lo || iso >= hi) continue;

      const pts = [];
      const edges = [
        [i0, i1, v0, v1],
        [i1, i2, v1, v2],
        [i2, i0, v2, v0],
      ];
      for (let e = 0; e < 3; e++) {
        const [a, b, va, vb] = edges[e];
        if ((va <= iso && vb > iso) || (vb <= iso && va > iso)) {
          const frac = (iso - va) / (vb - va);
          const u = nodes2d[a * 2] + (nodes2d[b * 2] - nodes2d[a * 2]) * frac;
          const v = nodes2d[a * 2 + 1] + (nodes2d[b * 2 + 1] - nodes2d[a * 2 + 1]) * frac;
          pts.push(toWorld(u, v));
        }
      }
      if (pts.length === 2) {
        segs.push(pts[0][0], pts[0][1], pts[0][2], pts[1][0], pts[1][1], pts[1][2]);
      }
    }
  }
  return new Float32Array(segs);
}

/**
 * Trilinear sample of a regular 3D scalar field `arr[nx*ny*nz]`.
 */
function sampleVolTrilinear(arr, nx, ny, nz, fx, fy, fz) {
  if (!arr || nx < 1 || ny < 1 || nz < 1) return 0;
  const x = Math.max(0, Math.min(nx - 1, fx));
  const y = Math.max(0, Math.min(ny - 1, fy));
  const z = Math.max(0, Math.min(nz - 1, fz));
  const x0 = Math.floor(x), x1 = Math.min(nx - 1, x0 + 1);
  const y0 = Math.floor(y), y1 = Math.min(ny - 1, y0 + 1);
  const z0 = Math.floor(z), z1 = Math.min(nz - 1, z0 + 1);
  const tx = x - x0, ty = y - y0, tz = z - z0;
  const at = (i, j, k) => arr[(k * ny + j) * nx + i];
  const c00 = at(x0, y0, z0) * (1 - tx) + at(x1, y0, z0) * tx;
  const c10 = at(x0, y1, z0) * (1 - tx) + at(x1, y1, z0) * tx;
  const c01 = at(x0, y0, z1) * (1 - tx) + at(x1, y0, z1) * tx;
  const c11 = at(x0, y1, z1) * (1 - tx) + at(x1, y1, z1) * tx;
  const c0 = c00 * (1 - ty) + c10 * ty;
  const c1 = c01 * (1 - ty) + c11 * ty;
  return c0 * (1 - tz) + c1 * tz;
}

/**
 * Compute derived vorticity magnitude and Q-criterion on a 3D velocity grid.
 */
function computeVorticityAndQ(ux, uy, uz, nx, ny, nz, size) {
  const n = nx * ny * nz;
  const vort = new Float32Array(n);
  const qcrit = new Float32Array(n);
  const dx = size[0] / Math.max(1, nx - 1);
  const dy = size[1] / Math.max(1, ny - 1);
  const dz = size[2] / Math.max(1, nz - 1);
  const at = (a, i, j, k) => (a ? a[(k * ny + j) * nx + i] : 0);

  for (let k = 0; k < nz; k++) {
    const km = Math.max(0, k - 1), kp = Math.min(nz - 1, k + 1);
    const invDz = kp > km ? 1 / ((kp - km) * dz) : 0;
    for (let j = 0; j < ny; j++) {
      const jm = Math.max(0, j - 1), jp = Math.min(ny - 1, j + 1);
      const invDy = jp > jm ? 1 / ((jp - jm) * dy) : 0;
      for (let i = 0; i < nx; i++) {
        const im = Math.max(0, i - 1), ip = Math.min(nx - 1, i + 1);
        const invDx = ip > im ? 1 / ((ip - im) * dx) : 0;

        const dudx = (at(ux, ip, j, k) - at(ux, im, j, k)) * invDx;
        const dudy = (at(ux, i, jp, k) - at(ux, i, jm, k)) * invDy;
        const dudz = (at(ux, i, j, kp) - at(ux, i, j, km)) * invDz;

        const dvdx = (at(uy, ip, j, k) - at(uy, im, j, k)) * invDx;
        const dvdy = (at(uy, i, jp, k) - at(uy, i, jm, k)) * invDy;
        const dvdz = (at(uy, i, j, kp) - at(uy, i, j, km)) * invDz;

        const dwdx = (at(uz, ip, j, k) - at(uz, im, j, k)) * invDx;
        const dwdy = (at(uz, i, jp, k) - at(uz, i, jm, k)) * invDy;
        const dwdz = (at(uz, i, j, kp) - at(uz, i, j, km)) * invDz;

        const wx = dwdy - dvdz;
        const wy = dudz - dwdx;
        const wz = dvdx - dudy;
        const idx = (k * ny + j) * nx + i;
        vort[idx] = Math.hypot(wx, wy, wz);

        // Q = 0.5 * (||Omega||^2 - ||S||^2)
        const sxx = dudx, syy = dvdy, szz = dwdz;
        const sxy = 0.5 * (dudy + dvdx);
        const sxz = 0.5 * (dudz + dwdx);
        const syz = 0.5 * (dvdz + dwdy);
        const s2 = sxx * sxx + syy * syy + szz * szz + 2 * (sxy * sxy + sxz * sxz + syz * syz);
        const o2 = 0.5 * (wx * wx + wy * wy + wz * wz);
        qcrit[idx] = 0.5 * (o2 - s2);
      }
    }
  }
  return { vort, qcrit };
}

/**
 * Trace 3D RK2 streamlines in a CFD volume.
 */
function traceCfdStreamlines(ux, uy, uz, solid, nx, ny, nz, lo, size, nSeeds = 28) {
  const lines = [];
  if (!ux || !uy) return lines;
  const maxDim = Math.max(size[0], size[1], size[2]);
  const stepLen = maxDim / Math.max(24, Math.max(nx, ny, nz) * 1.5);
  const maxSteps = 120;

  const sampleVel = (px, py, pz) => {
    const fx = ((px - lo[0]) / Math.max(1e-12, size[0])) * (nx - 1);
    const fy = ((py - lo[1]) / Math.max(1e-12, size[1])) * (ny - 1);
    const fz = ((pz - lo[2]) / Math.max(1e-12, size[2])) * (nz - 1);
    if (fx < 0 || fx > nx - 1 || fy < 0 || fy > ny - 1 || fz < 0 || fz > nz - 1) return null;
    if (solid) {
      const si = (Math.round(fz) * ny + Math.round(fy)) * nx + Math.round(fx);
      if (solid[si] > 0) return null;
    }
    const vx = sampleVolTrilinear(ux, nx, ny, nz, fx, fy, fz);
    const vy = sampleVolTrilinear(uy, nx, ny, nz, fx, fy, fz);
    const vz = uz ? sampleVolTrilinear(uz, nx, ny, nz, fx, fy, fz) : 0;
    const spd = Math.hypot(vx, vy, vz);
    if (!Number.isFinite(spd) || spd < 1e-9) return null;
    return [vx, vy, vz, spd];
  };

  // Seed a clean 3D rake across the domain interior
  const nyS = Math.max(2, Math.round(Math.sqrt(nSeeds)));
  const nzS = Math.max(2, Math.round(nSeeds / nyS));
  const xSeed = lo[0] + size[0] * 0.12;
  const seeds = [];
  for (let kz = 0; kz < nzS; kz++) {
    for (let jy = 0; jy < nyS; jy++) {
      seeds.push([
        xSeed,
        lo[1] + size[1] * ((jy + 0.5) / nyS),
        lo[2] + size[2] * ((kz + 0.5) / nzS),
      ]);
    }
  }

  for (let s = 0; s < seeds.length; s++) {
    const pts = [];
    let [px, py, pz] = seeds[s];
    for (let it = 0; it < maxSteps; it++) {
      const v1 = sampleVel(px, py, pz);
      if (!v1) break;
      pts.push([px, py, pz, v1[3]]);
      const dt = stepLen / v1[3];
      const mx = px + 0.5 * dt * v1[0];
      const my = py + 0.5 * dt * v1[1];
      const mz = pz + 0.5 * dt * v1[2];
      const v2 = sampleVel(mx, my, mz);
      if (!v2) break;
      const dt2 = stepLen / v2[3];
      px += dt2 * v2[0];
      py += dt2 * v2[1];
      pz += dt2 * v2[2];
    }
    if (pts.length >= 3) lines.push(pts);
  }
  return lines;
}

/**
 * Spatial hash grid over a 3D tet mesh + bidirectional RK4 B-field streamline tracer.
 */
function traceMag3dStreamlines(verts, tets, bx, by, bz, elemRegion, airRegion, nSeeds = 32) {
  const lines = [];
  if (!verts || !tets || !bx || !by || !bz) return lines;
  const nTets = Math.floor(tets.length / 4);
  if (nTets === 0) return lines;

  // Compute bounds and centroids
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < verts.length; i += 3) {
    const x = verts[i], y = verts[i + 1], z = verts[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const spanX = Math.max(1e-9, maxX - minX);
  const spanY = Math.max(1e-9, maxY - minY);
  const spanZ = Math.max(1e-9, maxZ - minZ);
  const spanMax = Math.max(spanX, spanY, spanZ);

  const G = 12;
  const buckets = new Array(G * G * G);
  const centroids = new Float32Array(nTets * 3);
  const bMags = new Float32Array(nTets);

  for (let t = 0; t < nTets; t++) {
    const base = t * 4;
    let cx = 0, cy = 0, cz = 0;
    let tMinX = Infinity, tMinY = Infinity, tMinZ = Infinity;
    let tMaxX = -Infinity, tMaxY = -Infinity, tMaxZ = -Infinity;
    for (let k = 0; k < 4; k++) {
      const vi = tets[base + k] * 3;
      const x = verts[vi], y = verts[vi + 1], z = verts[vi + 2];
      cx += x; cy += y; cz += z;
      if (x < tMinX) tMinX = x; if (x > tMaxX) tMaxX = x;
      if (y < tMinY) tMinY = y; if (y > tMaxY) tMaxY = y;
      if (z < tMinZ) tMinZ = z; if (z > tMaxZ) tMaxZ = z;
    }
    centroids[t * 3] = cx * 0.25;
    centroids[t * 3 + 1] = cy * 0.25;
    centroids[t * 3 + 2] = cz * 0.25;
    bMags[t] = Math.hypot(bx[t], by[t], bz[t]);

    const ix0 = Math.max(0, Math.min(G - 1, Math.floor(((tMinX - minX) / spanX) * G)));
    const ix1 = Math.max(0, Math.min(G - 1, Math.floor(((tMaxX - minX) / spanX) * G)));
    const iy0 = Math.max(0, Math.min(G - 1, Math.floor(((tMinY - minY) / spanY) * G)));
    const iy1 = Math.max(0, Math.min(G - 1, Math.floor(((tMaxY - minY) / spanY) * G)));
    const iz0 = Math.max(0, Math.min(G - 1, Math.floor(((tMinZ - minZ) / spanZ) * G)));
    const iz1 = Math.max(0, Math.min(G - 1, Math.floor(((tMaxZ - minZ) / spanZ) * G)));
    for (let iz = iz0; iz <= iz1; iz++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let ix = ix0; ix <= ix1; ix++) {
          const bi = (iz * G + iy) * G + ix;
          if (!buckets[bi]) buckets[bi] = [];
          buckets[bi].push(t);
        }
      }
    }
  }

  const pointInTet = (px, py, pz, t) => {
    const base = t * 4;
    const i0 = tets[base] * 3, i1 = tets[base + 1] * 3, i2 = tets[base + 2] * 3, i3 = tets[base + 3] * 3;
    const ax = verts[i0], ay = verts[i0 + 1], az = verts[i0 + 2];
    const ux = verts[i1] - ax, uy = verts[i1 + 1] - ay, uz = verts[i1 + 2] - az;
    const vx = verts[i2] - ax, vy = verts[i2 + 1] - ay, vz = verts[i2 + 2] - az;
    const wx = verts[i3] - ax, wy = verts[i3 + 1] - ay, wz = verts[i3 + 2] - az;
    const det = ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx);
    if (Math.abs(det) < 1e-22) return false;
    const dx = px - ax, dy = py - ay, dz = pz - az;
    const inv = 1 / det;
    const l1 = (dx * (vy * wz - vz * wy) - dy * (vx * wz - vz * wx) + dz * (vx * wy - vy * wx)) * inv;
    if (l1 < -1e-4 || l1 > 1.0001) return false;
    const l2 = (ux * (dy * wz - dz * wy) - uy * (dx * wz - dz * wx) + uz * (dx * wy - dy * wx)) * inv;
    if (l2 < -1e-4 || l1 + l2 > 1.0001) return false;
    const l3 = (ux * (vy * dz - vz * dy) - uy * (vx * dz - vz * dx) + uz * (vx * dy - vy * dx)) * inv;
    return l3 >= -1e-4 && l1 + l2 + l3 <= 1.0001;
  };

  const sampleB = (px, py, pz) => {
    const ix = Math.floor(((px - minX) / spanX) * G);
    const iy = Math.floor(((py - minY) / spanY) * G);
    const iz = Math.floor(((pz - minZ) / spanZ) * G);
    if (ix < 0 || ix >= G || iy < 0 || iy >= G || iz < 0 || iz >= G) return null;
    const list = buckets[(iz * G + iy) * G + ix];
    if (!list) return null;
    for (let k = 0; k < list.length; k++) {
      const t = list[k];
      if (pointInTet(px, py, pz, t)) {
        const m = bMags[t];
        if (m < 1e-12) return null;
        return [bx[t], by[t], bz[t], m];
      }
    }
    return null;
  };

  // Pick seed centroids with highest |B| (preferring non-air regions)
  const cand = [];
  for (let t = 0; t < nTets; t++) {
    const nonAir = elemRegion && airRegion !== undefined ? elemRegion[t] !== airRegion : true;
    if (bMags[t] > 1e-9) cand.push([t, bMags[t] * (nonAir ? 2.0 : 1.0)]);
  }
  cand.sort((a, b) => b[1] - a[1]);
  const stride = Math.max(1, Math.floor(Math.min(cand.length, nSeeds * 6) / Math.max(1, nSeeds)));
  const stepLen = spanMax * 0.025;

  const traceDir = (sx, sy, sz, dir) => {
    const pts = [];
    let px = sx, py = sy, pz = sz;
    for (let it = 0; it < 48; it++) {
      const k1 = sampleB(px, py, pz);
      if (!k1) break;
      const h = (dir * stepLen) / k1[3];
      const k2 = sampleB(px + 0.5 * h * k1[0], py + 0.5 * h * k1[1], pz + 0.5 * h * k1[2]);
      if (!k2) break;
      const k3 = sampleB(px + 0.5 * h * k2[0], py + 0.5 * h * k2[1], pz + 0.5 * h * k2[2]);
      if (!k3) break;
      const k4 = sampleB(px + h * k3[0], py + h * k3[1], pz + h * k3[2]);
      if (!k4) break;
      px += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      py += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      pz += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
      pts.push([px, py, pz, k1[3]]);
    }
    return pts;
  };

  for (let s = 0; s < Math.min(cand.length, nSeeds * stride); s += stride) {
    const t = cand[s][0];
    const sx = centroids[t * 3], sy = centroids[t * 3 + 1], sz = centroids[t * 3 + 2];
    const bwd = traceDir(sx, sy, sz, -1).reverse();
    const fwd = traceDir(sx, sy, sz, +1);
    const full = [...bwd, [sx, sy, sz, bMags[t]], ...fwd];
    if (full.length >= 3) lines.push(full);
  }
  return lines;
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. DOM Shell Construction (Resilient to minimal HTML templates)
// ═══════════════════════════════════════════════════════════════════════════

function ensureDomShell(config, manifest) {
  let root = document.getElementById('omp-root');
  if (!root) {
    root = document.createElement('div');
    root.id = 'omp-root';
    document.body.innerHTML = '';
    document.body.appendChild(root);
  }

  const title = (config && config.title) || (manifest && manifest.title) || 'OpenMultiPhysics 3D Results';
  const studyKind = (manifest && manifest.studyKind) || 'transient';
  const disclaimer =
    (config && config.disclaimer) ||
    'Verification & Validation Notice: Numerical simulation output for engineering insight; independent verification and qualified Professional Engineer (PE) review are required prior to safety-critical use.';

  root.innerHTML = `
    <header id="topbar">
      <div class="brand-group">
        <span class="brand-mark">OMP</span>
        <span class="brand-title" id="ui-title"></span>
        <span class="study-badge" id="ui-study"></span>
      </div>
      <span class="toolbar-sep"></span>
      <div class="seg-group" id="renderer-toggle" title="Switch between real-time WebGL raster and MuTracer path tracing">
        <button class="seg-btn active" data-mode="raster" id="btn-mode-raster">Raster</button>
        <button class="seg-btn" data-mode="rt" id="btn-mode-rt">Ray Traced</button>
      </div>
      <span class="toolbar-sep"></span>
      <div class="cam-presets">
        <button class="tb-btn compact" data-cam="iso">Iso</button>
        <button class="tb-btn compact" data-cam="+x">+X</button>
        <button class="tb-btn compact" data-cam="-x">-X</button>
        <button class="tb-btn compact" data-cam="+y">+Y</button>
        <button class="tb-btn compact" data-cam="-y">-Y</button>
        <button class="tb-btn compact" data-cam="+z">+Z</button>
        <button class="tb-btn compact" data-cam="-z">-Z</button>
        <button class="tb-btn" data-cam="fit">Fit</button>
      </div>
      <span class="toolbar-spacer"></span>
      <button class="tb-btn" id="btn-wireframe" title="Toggle FE wireframe overlay">Wireframe</button>
      <button class="tb-btn" id="btn-theme" title="Toggle dark / light theme">Theme</button>
      <button class="tb-btn active" id="btn-sidebar" title="Toggle inspector sidebar">Panel</button>
    </header>
    <div id="main-area">
      <div id="viewport">
        <canvas id="raster-canvas"></canvas>
        <canvas id="rt-canvas"></canvas>
        <div id="marker-layer"></div>
        <div id="rt-status-pill">
          <span class="rt-dot" id="rt-dot"></span>
          <span id="rt-status-text">MuTracer</span>
          <div class="rt-progress-track"><div class="rt-progress-fill" id="rt-progress-fill"></div></div>
        </div>
        <div id="offline-banner"></div>
        <div id="colorbar-stack"></div>
        <canvas id="gizmo-canvas" width="184" height="184" title="Click axis to orient camera"></canvas>
        <div id="tooltip"></div>
      </div>
      <aside id="sidebar"></aside>
    </div>
    <footer id="bottombar" hidden>
      <button class="pb-btn" id="pb-play" title="Play / Pause (Space)">▶</button>
      <button class="pb-btn" id="pb-prev" title="Previous frame">◀</button>
      <button class="pb-btn" id="pb-next" title="Next frame">▶|</button>
      <input type="range" id="pb-scrubber" min="0" max="0" step="1" value="0" />
      <select class="ctrl-select" id="pb-speed" style="max-width:68px" title="Playback speed">
        <option value="0.25">0.25×</option>
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="2">2×</option>
        <option value="4">4×</option>
      </select>
      <label class="ctrl-check" title="Loop playback"><input type="checkbox" id="pb-loop" checked />Loop</label>
      <span id="pb-readout">Frame 1 / 1</span>
    </footer>
    <div id="footer-disclaimer">
      <span id="disclaimer-text"></span>
      <span>OpenMultiPhysics · OMP3D v1</span>
    </div>
    <div id="export-overlay">
      <div class="export-card">
        <div class="export-title" id="export-title">Rendering Image…</div>
        <div class="export-msg" id="export-msg">Preparing scene…</div>
        <div class="export-bar-track"><div class="export-bar-fill" id="export-bar-fill"></div></div>
        <div class="btn-row"><button class="btn-action" id="export-cancel">Cancel</button></div>
      </div>
    </div>
  `;

  document.getElementById('ui-title').textContent = title;
  document.getElementById('ui-study').textContent = studyKind;
  document.getElementById('disclaimer-text').textContent = disclaimer;
  document.title = `${title} — OpenMultiPhysics 3D`;

  return {
    viewport: document.getElementById('viewport'),
    rasterCanvas: document.getElementById('raster-canvas'),
    rtCanvas: document.getElementById('rt-canvas'),
    sidebar: document.getElementById('sidebar'),
    bottombar: document.getElementById('bottombar'),
    colorbarStack: document.getElementById('colorbar-stack'),
    gizmoCanvas: document.getElementById('gizmo-canvas'),
    markerLayer: document.getElementById('marker-layer'),
    tooltip: document.getElementById('tooltip'),
    offlineBanner: document.getElementById('offline-banner'),
    rtPill: document.getElementById('rt-status-pill'),
    rtDot: document.getElementById('rt-dot'),
    rtStatusText: document.getElementById('rt-status-text'),
    rtProgressFill: document.getElementById('rt-progress-fill'),
    exportOverlay: document.getElementById('export-overlay'),
    exportTitle: document.getElementById('export-title'),
    exportMsg: document.getElementById('export-msg'),
    exportBarFill: document.getElementById('export-bar-fill'),
    exportCancel: document.getElementById('export-cancel'),
  };
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    a.remove();
    URL.revokeObjectURL(url);
  }, 500);
}

// ═══════════════════════════════════════════════════════════════════════════
// 5. Full Interactive Three.js + MuTracer Viewer
// ═══════════════════════════════════════════════════════════════════════════

async function startThreeViewer(THREE, OrbitControls, RoomEnvironment, config, manifest, bin, dom) {
  const state = {
    theme: (config && config.defaultTheme) === 'light' ? 'light' : 'dark',
    colormap: (config && config.colormap) || 'viridis',
    wireframe: false,
    showAxes: false,
    showJointAxes: true,
    showMarkers: true,
    unlitData: false,
    // Playback
    nFrames: Math.max(
      1,
      (manifest.timeline && manifest.timeline.values && manifest.timeline.values.length) || 1
    ),
    frameFloat: 0,
    frameIdx: 0,
    playing: false,
    speed: 1.0,
    loop: true,
    // FE
    feField: (config && config.initialField) || 'auto',
    dispScale: Number.isFinite(config && config.displacementScale) ? config.displacementScale : 1.0,
    // Arrows / Contacts
    showForces: true,
    showMoments: true,
    showContacts: true,
    arrowComp: 'mag', // 'mag'|'x'|'y'|'z'
    arrowScale: 1.0,
    // CFD 3D
    cfdField: 'speed',
    cfdShowBox: true,
    cfdShowPlane: true,
    cfdShowSlice: true,
    cfdSliceAxis: 2,
    cfdSliceFrac: 0.5,
    cfdSliceAlpha: 0.9,
    cfdShowIso: false,
    cfdIsoFrac: 0.5,
    cfdIsoColorField: 'speed',
    cfdIsoAlpha: 0.78,
    cfdShowVectors: false,
    cfdShowStreamlines: false,
    cfdShowParticles: true,
    // Mag 3D
    mag3dField: 'bMag',
    mag3dShowSurf: true,
    mag3dSkipAir: true,
    mag3dShowSlice: true,
    mag3dSliceAxis: 2,
    mag3dSliceFrac: 0.5,
    mag3dSliceAlpha: 0.9,
    mag3dShowIso: false,
    mag3dIsoFrac: 0.45,
    mag3dIsoAlpha: 0.72,
    mag3dShowVectors: false,
    mag3dVectorH: false,
    mag3dShowStreamlines: false,
    mag3dHarmonicAnim: false,
    // Mag 2D
    mag2dField: 'bMag',
    mag2dShowContours: true,
    mag2dShowVectors: false,
    mag2dVectorH: false,
    mag2dHarmonicAnim: false,
    // Nozzle
    nozzleField: 'auto',
    nozzleSliceAngle: 0,
    nozzleColorWall: false,
    // WBM / Acoustics
    wbmFreqIdx: 0,
    wbmQty: 'real', // 'real'|'imag'|'mag'|'spl'|'phase'
    wbmPlaneAlpha: 0.88,
    wbmAnimate: true,
    wbmHoldAmp: false,
    // Modal
    modeIdx: 0,
    modeScale: 1.0,
    modeAnimate: true,
    // Harmonics
    harmFreqIdx: 0,
    harmField: 'disp', // 'none'|'disp'|'stress'|'temp'|'scalar'
    harmComp: 'mag', // 'mag'|'x'|'y'|'z'
    harmQty: 'mag', // 'real'|'imag'|'mag'|'phase'
    harmScale: 1.0,
    harmAnimate: true,
    harmHoldAmp: false,
    // Continuous phase (radians)
    phase: 0,
    // Active colorbars
    colorbars: [],
    // Component visibility map
    compVis: new Map(),
  };

  document.documentElement.setAttribute('data-theme', state.theme);
  let rtCtrl = null;

  // ── Renderer & Scene Setup ──────────────────────────────────────────────
  const renderer = new THREE.WebGLRenderer({
    canvas: dom.rasterCanvas,
    antialias: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const getThemeBgColor = () => new THREE.Color(state.theme === 'light' ? 0xe5e5e5 : 0x1b1b1b);
  scene.background = getThemeBgColor();

  // PMREM studio environment for Three.js PBR raster
  const pmrem = new THREE.PMREMGenerator(renderer);
  const roomEnvTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = roomEnvTex;
  scene.environmentIntensity = 0.72;

  // Balanced 3-point engineering lights (converted automatically by MuTracer THREESync too)
  const keyLight = new THREE.DirectionalLight(0xfff9f0, 1.55);
  keyLight.position.set(6, 10, 8);
  keyLight.castShadow = true;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.55);
  fillLight.position.set(-8, 4, -5);
  scene.add(fillLight);

  const ambLight = new THREE.AmbientLight(0xffffff, 0.25);
  scene.add(ambLight);

  // Root group rotating physics Z-up (X, Y, Z_up) -> Three.js / MuTracer Y-up (X, Z_up, -Y)
  const modelRoot = new THREE.Group();
  modelRoot.name = 'OMP_ModelRoot';
  if ((manifest.upAxis || 'Z').toUpperCase() === 'Z') {
    modelRoot.rotation.x = -Math.PI / 2;
  }
  scene.add(modelRoot);

  // Compute scene bounds in Y-up space
  const physMin = (manifest.bounds && Array.isArray(manifest.bounds.min) && manifest.bounds.min.length >= 3)
    ? manifest.bounds.min
    : [-1, -1, -1];
  const physMax = (manifest.bounds && Array.isArray(manifest.bounds.max) && manifest.bounds.max.length >= 3)
    ? manifest.bounds.max
    : [1, 1, 1];
  const rawSize = manifest.bounds && manifest.bounds.size;
  const physSize = Array.isArray(rawSize) && rawSize.length >= 3
    ? rawSize
    : [
        Math.max(1e-3, physMax[0] - physMin[0]),
        Math.max(1e-3, physMax[1] - physMin[1]),
        Math.max(1e-3, physMax[2] - physMin[2]),
      ];
  const spanFromArr = Math.hypot(physSize[0], physSize[1], physSize[2]);
  const sceneSpan = Math.max(
    1e-3,
    Number.isFinite(spanFromArr) && spanFromArr > 1e-6
      ? spanFromArr
      : typeof rawSize === 'number' && Number.isFinite(rawSize) && rawSize > 1e-6
        ? rawSize
        : 1.0
  );
  const physCenter = new THREE.Vector3(
    0.5 * (physMin[0] + physMax[0]),
    0.5 * (physMin[1] + physMax[1]),
    0.5 * (physMin[2] + physMax[2])
  );

  modelRoot.updateMatrixWorld(true);
  const worldCenter = physCenter.clone().applyMatrix4(modelRoot.matrixWorld);
  const worldBox = new THREE.Box3();
  for (let ix = 0; ix < 2; ix++) {
    for (let iy = 0; iy < 2; iy++) {
      for (let iz = 0; iz < 2; iz++) {
        const pt = new THREE.Vector3(
          ix ? physMax[0] : physMin[0],
          iy ? physMax[1] : physMin[1],
          iz ? physMax[2] : physMin[2]
        ).applyMatrix4(modelRoot.matrixWorld);
        worldBox.expandByPoint(pt);
      }
    }
  }

  const camera = new THREE.PerspectiveCamera(40, 1, Math.max(1e-4, sceneSpan * 0.002), sceneSpan * 100);
  const controls = new OrbitControls(camera, dom.rasterCanvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.copy(worldCenter);

  function setCameraPreset(preset) {
    const d = sceneSpan * 1.45;
    // Directions specified in physics Z-up coordinates, mapped through modelRoot
    let physDir = new THREE.Vector3(1, -1, 0.85);
    if (preset === '+x') physDir.set(1, 0, 0);
    else if (preset === '-x') physDir.set(-1, 0, 0);
    else if (preset === '+y') physDir.set(0, 1, 0);
    else if (preset === '-y') physDir.set(0, -1, 0);
    else if (preset === '+z') physDir.set(0, 0, 1);
    else if (preset === '-z') physDir.set(0, 0, -1);
    else if (preset === 'iso' || preset === 'fit') physDir.set(1, -1.15, 0.8);

    physDir.normalize();
    const wDir = physDir.clone().applyQuaternion(modelRoot.quaternion);
    camera.position.copy(worldCenter).addScaledVector(wDir, d);
    // Avoid gimbal lock when looking straight down +Z / -Z (which maps to ±Y in Three.js)
    if (Math.abs(wDir.y) > 0.995) {
      camera.up.set(0, 0, wDir.y > 0 ? -1 : 1);
    } else {
      camera.up.set(0, 1, 0);
    }
    controls.target.copy(worldCenter);
    controls.update();
    if (rtCtrl) rtCtrl.markDirty();
  }
  setCameraPreset('iso');

  // Position lights relative to scene scale
  keyLight.position.copy(worldCenter).add(new THREE.Vector3(sceneSpan * 1.6, sceneSpan * 2.4, sceneSpan * 1.8));
  keyLight.target.position.copy(worldCenter);
  scene.add(keyLight.target);
  fillLight.position.copy(worldCenter).add(new THREE.Vector3(-sceneSpan * 1.8, sceneSpan * 0.9, -sceneSpan * 1.2));

  // Component grouping for visibility toggles
  const compGroups = new Map();
  function getCompGroup(compId, fallbackName) {
    const key =
      compId !== undefined && compId !== null && compId !== ''
        ? String(compId)
        : '__misc__';
    let grp = compGroups.get(key);
    if (!grp) {
      grp = new THREE.Group();
      grp.name = fallbackName || key;
      grp.userData.compId = key;
      modelRoot.add(grp);
      compGroups.set(key, grp);
      state.compVis.set(key, true);
    }
    return grp;
  }

  // Register declared components
  const compMetaMap = new Map();
  for (const c of manifest.components || []) {
    const cid = c.id !== undefined && c.id !== null ? String(c.id) : '__misc__';
    compMetaMap.set(cid, c);
    getCompGroup(cid, c.name);
  }

  // ── Material Factory (PBR + embedded data-URL textures) ─────────────────
  const texLoader = new THREE.TextureLoader();
  const dataMeshesForUnlit = []; // { mesh, litMat, unlitMat }

  function loadDataUrlTex(url, isColor, uvScale) {
    if (!url) return null;
    const tex = texLoader.load(url);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    if (uvScale && Array.isArray(uvScale)) tex.repeat.set(uvScale[0] || 1, uvScale[1] || 1);
    else if (typeof uvScale === 'number' && uvScale > 0) tex.repeat.set(uvScale, uvScale);
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    return tex;
  }

  const materialTable = (manifest.materials || []).map((m) => {
    const col = m.color || [0.7, 0.74, 0.8, 1];
    const opacity = m.opacity !== undefined ? m.opacity : col[3] !== undefined ? col[3] : 1.0;
    const transmission = m.transmission || 0;
    const emissive = m.emissive || [0, 0, 0];
    const params = {
      color: new THREE.Color(col[0], col[1], col[2]),
      metalness: m.metallic !== undefined ? m.metallic : 0.15,
      roughness: m.roughness !== undefined ? m.roughness : 0.45,
      opacity,
      transparent: opacity < 0.995 || transmission > 0.01,
      transmission,
      ior: m.ior || 1.5,
      emissive: new THREE.Color(emissive[0], emissive[1], emissive[2]),
      emissiveIntensity: m.emissiveStrength || 0,
      side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    };
    const maps = m.maps || {};
    if (maps.baseColor) params.map = loadDataUrlTex(maps.baseColor, true, m.uvScale);
    if (maps.normal) params.normalMap = loadDataUrlTex(maps.normal, false, m.uvScale);
    if (maps.roughnessMetallic) {
      const rm = loadDataUrlTex(maps.roughnessMetallic, false, m.uvScale);
      params.roughnessMap = rm;
      params.metalnessMap = rm;
    }
    if (maps.opacity) {
      params.alphaMap = loadDataUrlTex(maps.opacity, false, m.uvScale);
      params.transparent = true;
    }
    return new THREE.MeshPhysicalMaterial(params);
  });

  function resolveMaterial(matIdx, fallbackColor, vertexColors = false, doubleSided = false) {
    let mat;
    if (typeof matIdx === 'number' && materialTable[matIdx]) {
      mat = materialTable[matIdx].clone();
    } else {
      const c = fallbackColor || [0.68, 0.74, 0.82, 1];
      const op = c[3] !== undefined ? c[3] : 1;
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(c[0], c[1], c[2]),
        metalness: 0.15,
        roughness: 0.42,
        opacity: op,
        transparent: op < 0.995,
      });
    }
    if (vertexColors) {
      mat.vertexColors = true;
      mat.color.setHex(0xffffff);
    }
    if (doubleSided) mat.side = THREE.DoubleSide;
    return mat;
  }

  function registerDataMesh(mesh, litMat) {
    const unlitMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: litMat.side,
      transparent: litMat.transparent,
      opacity: litMat.opacity,
    });
    dataMeshesForUnlit.push({ mesh, litMat, unlitMat });
    if (state.unlitData) mesh.material = unlitMat;
  }

  function applyUnlitDataMode(unlit) {
    state.unlitData = !!unlit;
    for (let i = 0; i < dataMeshesForUnlit.length; i++) {
      const e = dataMeshesForUnlit[i];
      e.unlitMat.opacity = e.litMat.opacity;
      e.unlitMat.transparent = e.litMat.transparent;
      e.unlitMat.side = e.litMat.side;
      e.mesh.material = state.unlitData ? e.unlitMat : e.litMat;
    }
  }

  // Interactive raycast pick list
  const pickTargets = [];

  // ── A. Rigid Bodies ─────────────────────────────────────────────────────
  const bodyItems = [];
  for (const b of manifest.bodies || []) {
    const g = b.geom || {};
    let geom = null;
    if (g.type === 'box') {
      const s = g.size || (g.half ? [g.half[0] * 2, g.half[1] * 2, g.half[2] * 2] : [1, 1, 1]);
      geom = new THREE.BoxGeometry(s[0], s[1], s[2]);
    } else if (g.type === 'sphere') {
      const r = g.r || g.radius || 0.5;
      geom = new THREE.SphereGeometry(r, 28, 20);
    } else if (g.type === 'cylinder') {
      const r = g.r || g.radius || 0.25;
      const h = g.length || g.h || g.height || (g.halfLength ? g.halfLength * 2 : 1.0);
      geom = new THREE.CylinderGeometry(r, r, h, 32);
      const ax = g.axis !== undefined ? g.axis : 2;
      if (ax === 0) geom.rotateZ(-Math.PI / 2);
      else if (ax === 2) geom.rotateX(Math.PI / 2);
    } else if (g.type === 'ellipsoid') {
      const rad = g.radii || g.r || [0.5, 0.5, 0.5];
      geom = new THREE.SphereGeometry(1, 28, 20);
      geom.scale(rad[0], rad[1], rad[2]);
    } else if (g.type === 'trisurf') {
      const pos = bin.read(g.pos || g.verts);
      const idx = bin.read(g.idx || g.tris);
      if (pos && pos.length >= 9) {
        geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
        if (idx && idx.length) geom.setIndex(new THREE.BufferAttribute(idx, 1));
        const norm = bin.read(g.norm);
        if (norm && norm.length === pos.length) {
          geom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(norm), 3));
        } else {
          geom.computeVertexNormals();
        }
        const uv = bin.read(g.uv);
        if (uv && uv.length === (pos.length / 3) * 2) {
          geom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uv), 2));
        }
      }
    }
    if (!geom) continue;

    // Apply local offset if provided
    if (b.offset && b.offset.length >= 3) {
      if (b.offset.length >= 7) {
        const qOff = new THREE.Quaternion(b.offset[4], b.offset[5], b.offset[6], b.offset[3]);
        const mOff = new THREE.Matrix4().compose(
          new THREE.Vector3(b.offset[0], b.offset[1], b.offset[2]),
          qOff,
          new THREE.Vector3(1, 1, 1)
        );
        geom.applyMatrix4(mOff);
      } else {
        geom.translate(b.offset[0], b.offset[1], b.offset[2]);
      }
    }

    const mat = resolveMaterial(b.mat, b.color, false, g.type === 'trisurf');
    const mesh = new THREE.Mesh(geom, mat);
    mesh.name = b.name || b.compId || 'Body';
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.ompLabel = mesh.name;
    getCompGroup(b.compId, b.name).add(mesh);
    pickTargets.push(mesh);

    const poses = bin.read(b.poses);
    const nPoseFrames = poses ? Math.floor(poses.length / 7) : 0;
    bodyItems.push({
      spec: b,
      mesh,
      poses,
      nPoseFrames,
      restPos: poses && poses.length >= 3 ? new THREE.Vector3(poses[0], poses[1], poses[2]) : new THREE.Vector3(),
      restQuat:
        poses && poses.length >= 7
          ? new THREE.Quaternion(poses[4], poses[5], poses[6], poses[3])
          : new THREE.Quaternion(),
    });
  }

  // ── B. FE Meshes (Solids, Shells, and 1D Beams/Cables/Trusses) ──────────
  const feItems = [];
  const feScalarCatalogue = new Map(); // key -> { key, label, unit, signed, min, max }
  const feWireframes = [];

  for (const fe of manifest.feMeshes || []) {
    const refPos = bin.read(fe.refPos);
    if (!refPos || refPos.length < 3) continue;
    const nVerts = Math.floor(refPos.length / 3);
    const tris = bin.read(fe.tris);
    const lines = bin.read(fe.lines);
    const grp = getCompGroup(fe.compId, fe.name);

    for (const sc of fe.scalars || []) {
      const prev = feScalarCatalogue.get(sc.key);
      if (!prev) {
        feScalarCatalogue.set(sc.key, {
          key: sc.key,
          label: sc.label || sc.key,
          unit: sc.unit || '',
          signed: !!sc.signed,
          min: Number.isFinite(sc.globalMin) ? sc.globalMin : Infinity,
          max: Number.isFinite(sc.globalMax) ? sc.globalMax : -Infinity,
        });
      } else {
        if (Number.isFinite(sc.globalMin)) prev.min = Math.min(prev.min, sc.globalMin);
        if (Number.isFinite(sc.globalMax)) prev.max = Math.max(prev.max, sc.globalMax);
      }
    }

    let triMesh = null;
    let triGeom = null;
    let triMat = null;
    let wireObj = null;
    const curPos = new Float32Array(refPos);
    const colArr = new Float32Array(nVerts * 3).fill(1);
    const curScalarPerVert = new Float32Array(nVerts);

    if (tris && tris.length >= 3) {
      triGeom = new THREE.BufferGeometry();
      triGeom.setAttribute('position', new THREE.BufferAttribute(curPos, 3));
      triGeom.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
      triGeom.setIndex(new THREE.BufferAttribute(tris, 1));
      triGeom.computeVertexNormals();

      triMat = resolveMaterial(fe.mat, fe.color, false, true);
      triMesh = new THREE.Mesh(triGeom, triMat);
      triMesh.name = fe.name || fe.compId || 'FE Mesh';
      triMesh.castShadow = true;
      triMesh.receiveShadow = true;
      triMesh.userData.ompLabel = triMesh.name;
      triMesh.userData.feItem = null;
      grp.add(triMesh);
      pickTargets.push(triMesh);
      registerDataMesh(triMesh, triMat);

      const wireGeom = new THREE.WireframeGeometry(triGeom);
      const wireMat = new THREE.LineBasicMaterial({
        color: 0x0f172a,
        transparent: true,
        opacity: 0.28,
      });
      wireObj = new THREE.LineSegments(wireGeom, wireMat);
      wireObj.visible = state.wireframe;
      grp.add(wireObj);
      feWireframes.push(wireObj);
    }

    // 1D Beams / Cables / Trusses
    let beamInst = null;
    let beamLines = null;
    let beamMat = null;
    const nSegs = lines ? Math.floor(lines.length / 2) : 0;
    if (nSegs > 0) {
      const radius = Number.isFinite(fe.lineRadius) && fe.lineRadius > 0 ? fe.lineRadius : 0;
      if (radius > 0) {
        const cylGeom = new THREE.CylinderGeometry(radius, radius, 1, 10, 1);
        beamMat = resolveMaterial(fe.mat, fe.color, false, false);
        beamInst = new THREE.InstancedMesh(cylGeom, beamMat, nSegs);
        beamInst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(nSegs * 3).fill(1), 3);
        beamInst.name = `${fe.name || 'Beam'} (1D)`;
        beamInst.userData.ompLabel = beamInst.name;
        grp.add(beamInst);
        pickTargets.push(beamInst);
      } else {
        const lPos = new Float32Array(nSegs * 6);
        const lCol = new Float32Array(nSegs * 6).fill(1);
        const lGeom = new THREE.BufferGeometry();
        lGeom.setAttribute('position', new THREE.BufferAttribute(lPos, 3));
        lGeom.setAttribute('color', new THREE.BufferAttribute(lCol, 3));
        const lMat = new THREE.LineBasicMaterial({ vertexColors: true });
        beamLines = new THREE.LineSegments(lGeom, lMat);
        grp.add(beamLines);
      }
    }

    const item = {
      spec: fe,
      nVerts,
      refPos,
      curPos,
      colArr,
      curScalarPerVert,
      tris,
      lines,
      nSegs,
      triMesh,
      triGeom,
      triMat,
      wireObj,
      beamInst,
      beamLines,
      beamMat,
      baseColor: fe.color || [0.66, 0.72, 0.80, 1],
      activeScalarLabel: '',
      activeScalarUnit: '',
      hasActiveScalar: false,
    };
    if (triMesh) triMesh.userData.feItem = item;
    feItems.push(item);
  }

  // Pick initial FE field (accepts both "stress" and "fe:stress"; falls back if filtered out)
  const feFieldList = Array.from(feScalarCatalogue.values());
  const feHasDisp = feItems.some((f) => f.spec.framePos);
  const rawInitField = (config && typeof config.initialField === 'string' && config.initialField.trim()) || '';
  if (rawInitField.startsWith('fe:')) {
    state.feField = rawInitField.slice(3);
  }
  const feFieldValid = (k) =>
    k === 'none' || (k === 'disp' && feHasDisp) || feFieldList.some((s) => s.key === k);
  if (state.feField === 'auto' || !feFieldValid(state.feField)) {
    if (feFieldList.length > 0) {
      const preferred =
        feFieldList.find((s) => /stress|vm|von/i.test(s.key)) ||
        feFieldList.find((s) => /temp/i.test(s.key)) ||
        feFieldList[0];
      state.feField = preferred.key;
    } else if (feHasDisp) {
      state.feField = 'disp';
    } else {
      state.feField = 'none';
    }
  }

  // ── C. Floors & Terrains (Static & Deformable SCM Soil) ─────────────────
  for (const fl of manifest.floors || []) {
    const sz = fl.size || sceneSpan * 4;
    const geom = new THREE.PlaneGeometry(sz, sz);
    const c = fl.color || [0.24, 0.27, 0.32, 1];
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(c[0], c[1], c[2]),
      roughness: 0.88,
      metalness: 0.05,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.position.set(physCenter.x, physCenter.y, fl.height || 0);
    mesh.receiveShadow = true;
    mesh.name = fl.name || 'Floor';
    getCompGroup(fl.compId, fl.name).add(mesh);
  }

  const terrainItems = [];
  for (const tr of manifest.terrains || []) {
    const nx = tr.nx || 2;
    const ny = tr.ny || 2;
    const baseH = bin.read(tr.heights);
    if (!baseH || baseH.length < nx * ny) continue;
    const pos = new Float32Array(nx * ny * 3);
    const col = new Float32Array(nx * ny * 3);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const k = iy * nx + ix;
        pos[k * 3] = tr.x0 + ix * tr.dx;
        pos[k * 3 + 1] = tr.y0 + iy * tr.dy;
        pos[k * 3 + 2] = baseH[k];
        col[k * 3] = 0.44;
        col[k * 3 + 1] = 0.36;
        col[k * 3 + 2] = 0.28;
      }
    }
    const idx = new Uint32Array((nx - 1) * (ny - 1) * 6);
    let p = 0;
    for (let iy = 0; iy < ny - 1; iy++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const a = iy * nx + ix;
        const b = a + 1;
        const c = a + nx;
        const d = c + 1;
        idx[p++] = a; idx[p++] = b; idx[p++] = d;
        idx[p++] = a; idx[p++] = d; idx[p++] = c;
      }
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geom.setIndex(new THREE.BufferAttribute(idx, 1));
    geom.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.02,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.receiveShadow = true;
    mesh.name = tr.name || 'Terrain';
    mesh.userData.ompLabel = mesh.name;
    getCompGroup(tr.compId, tr.name).add(mesh);
    pickTargets.push(mesh);
    terrainItems.push({ spec: tr, nx, ny, baseH, pos, col, geom, mesh });
  }

  // ── D. Links (Rod / Actuator / 8-turn Helical Spring) ───────────────────
  const linkItems = [];
  const unitCylGeom = new THREE.CylinderGeometry(1, 1, 1, 14);
  for (const lk of manifest.links || []) {
    const endpoints = bin.read(lk.endpoints);
    if (!endpoints || endpoints.length < 6) continue;
    const grp = getCompGroup(lk.compId, lk.name);
    const c = lk.color || [0.75, 0.78, 0.84, 1];
    const r = lk.r || sceneSpan * 0.012;
    const style = lk.style || 'rod';

    if (style === 'spring') {
      const mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(c[0], c[1], c[2]),
        metalness: 0.72,
        roughness: 0.28,
      });
      const turns = 8;
      const nSeg = turns * 10;
      const nRad = 6;
      const nVerts = (nSeg + 1) * (nRad + 1);
      const posArr = new Float32Array(nVerts * 3);
      const nrmArr = new Float32Array(nVerts * 3);
      const indices = [];
      for (let i = 0; i < nSeg; i++) {
        for (let j = 0; j < nRad; j++) {
          const a = i * (nRad + 1) + j;
          const b = (i + 1) * (nRad + 1) + j;
          const cIdx = (i + 1) * (nRad + 1) + j + 1;
          const d = i * (nRad + 1) + j + 1;
          indices.push(a, b, d, b, cIdx, d);
        }
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      geom.setAttribute('normal', new THREE.BufferAttribute(nrmArr, 3));
      geom.setIndex(indices);
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = true;
      mesh.name = lk.name || 'Spring';
      grp.add(mesh);
      linkItems.push({
        spec: lk,
        style,
        r,
        endpoints,
        mesh,
        springMeta: { turns, nSeg, nRad, wireR: r * 0.42, coilR: r * 2.2 },
      });
    } else if (style === 'actuator') {
      const matOuter = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(c[0], c[1], c[2]),
        metalness: 0.35,
        roughness: 0.4,
      });
      const matRod = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(0.86, 0.88, 0.92),
        metalness: 0.88,
        roughness: 0.18,
      });
      const outer = new THREE.Mesh(unitCylGeom, matOuter);
      const inner = new THREE.Mesh(unitCylGeom, matRod);
      outer.castShadow = true;
      inner.castShadow = true;
      grp.add(outer, inner);
      linkItems.push({ spec: lk, style, r, endpoints, outer, inner });
    } else {
      const mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(c[0], c[1], c[2]),
        metalness: 0.65,
        roughness: 0.32,
      });
      const rod = new THREE.Mesh(unitCylGeom, mat);
      rod.castShadow = true;
      grp.add(rod);
      linkItems.push({ spec: lk, style: 'rod', r, endpoints, rod });
    }
  }

  // ── E. Joints & Markers ─────────────────────────────────────────────────
  const jointAxisObjs = [];
  const jointItems = [];
  for (const jt of manifest.joints || []) {
    const grp = getCompGroup(jt.compId, jt.name);
    const sz = jt.size || sceneSpan * 0.02;
    const posArr = Array.isArray(jt.pos) ? jt.pos : bin.read(jt.pos);
    const axArr = Array.isArray(jt.axis) ? jt.axis : bin.read(jt.axis);
    const px = posArr && posArr.length >= 3 ? posArr[0] : 0;
    const py = posArr && posArr.length >= 3 ? posArr[1] : 0;
    const pz = posArr && posArr.length >= 3 ? posArr[2] : 0;
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(sz * 0.45, 14, 10),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.35, metalness: 0.4 })
    );
    dot.position.set(px, py, pz);
    dot.name = jt.name || 'Joint';
    dot.userData.ompLabel = dot.name;
    grp.add(dot);
    pickTargets.push(dot);

    let axGrp = null;
    if (axArr && axArr.length >= 3) {
      const ax = new THREE.Vector3(axArr[0], axArr[1], axArr[2]);
      if (ax.lengthSq() > 1e-12) {
        ax.normalize();
        axGrp = new THREE.Group();
        axGrp.position.set(px, py, pz);
        axGrp.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax);
        const shaft = new THREE.Mesh(
          new THREE.CylinderGeometry(sz * 0.14, sz * 0.14, sz * 2.4, 10),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.4 })
        );
        const cone = new THREE.Mesh(
          new THREE.ConeGeometry(sz * 0.32, sz * 0.7, 12),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.4 })
        );
        cone.position.y = sz * 1.45;
        axGrp.add(shaft, cone);
        axGrp.visible = state.showJointAxes;
        grp.add(axGrp);
        jointAxisObjs.push(axGrp);
      }
    }
    jointItems.push({ posArr, axArr, dot, axGrp });
  }

  const markerItems = [];
  for (const mk of manifest.markers || []) {
    const posArr = Array.isArray(mk.pos) ? mk.pos : bin.read(mk.pos);
    const px = posArr && posArr.length >= 3 ? posArr[0] : 0;
    const py = posArr && posArr.length >= 3 ? posArr[1] : 0;
    const pz = posArr && posArr.length >= 3 ? posArr[2] : 0;
    const grp = getCompGroup(mk.compId, mk.name);
    const dot = new THREE.Mesh(
      new THREE.OctahedronGeometry(sceneSpan * 0.012, 0),
      new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.35 })
    );
    dot.position.set(px, py, pz);
    grp.add(dot);

    const lbl = document.createElement('div');
    lbl.className = 'omp-marker-label';
    lbl.textContent = mk.name || mk.kind || 'Marker';
    dom.markerLayer.appendChild(lbl);
    markerItems.push({ spec: mk, posArr, pos: new THREE.Vector3(px, py, pz), dot, lbl });
  }

  // ── F. Glyphs (Mechanism schematic tone-colored segments + RT tubes) ────
  const GLYPH_TONE_RGB = [
    [0.52, 0.56, 0.64], // 0 Housing
    [0.30, 0.62, 0.96], // 1 Moving
    [0.95, 0.68, 0.18], // 2 Pin
    [0.24, 0.78, 0.52], // 3 Belt
    [0.72, 0.76, 0.82], // 4 Tick
    [0.94, 0.28, 0.28], // 5 Warn
  ];
  const glyphItems = [];
  for (const gl of manifest.glyphs || []) {
    if (!gl.frames || !gl.frames.length) continue;
    const grp = getCompGroup(gl.compId, gl.name);
    const geom = new THREE.BufferGeometry();
    const mat = new THREE.LineBasicMaterial({ vertexColors: true });
    const lineObj = new THREE.LineSegments(geom, mat);
    grp.add(lineObj);

    const tubeMat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.2 });
    const tubeInst = new THREE.InstancedMesh(unitCylGeom, tubeMat, 1);
    tubeInst.visible = false;
    grp.add(tubeInst);
    glyphItems.push({ spec: gl, grp, geom, lineObj, tubeMat, tubeInst });
  }

  // ── G. DEM Particles ────────────────────────────────────────────────────
  const particleItems = [];
  const lowSphereGeom = new THREE.IcosahedronGeometry(1, 1);
  for (const pt of manifest.particles || []) {
    if (!pt.frames || !pt.frames.length) continue;
    const grp = getCompGroup(pt.compId, pt.name);
    let maxCount = 1;
    for (const fr of pt.frames) {
      const p = bin.read(fr.pos);
      if (p) maxCount = Math.max(maxCount, Math.floor(p.length / 3));
    }
    const c = pt.color || [0.78, 0.58, 0.34, 1];
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(1, 1, 1),
      roughness: 0.55,
      metalness: 0.1,
    });
    const inst = new THREE.InstancedMesh(lowSphereGeom, mat, maxCount);
    inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxCount * 3).fill(1), 3);
    inst.castShadow = true;
    inst.receiveShadow = true;
    grp.add(inst);
    particleItems.push({
      spec: pt,
      radius: pt.radius || sceneSpan * 0.012,
      baseCol: c,
      inst,
      maxCount,
    });
  }

  // ── H. Valvetrains (Dynamic per-frame mesh) ─────────────────────────────
  const valvetrainItems = [];
  for (const vt of manifest.valvetrains || []) {
    if (!vt.frames || !vt.frames.length) continue;
    const grp = getCompGroup(vt.compId, vt.name);
    const geom = new THREE.BufferGeometry();
    const mat = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.32,
      metalness: 0.45,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.name = vt.name || 'Valvetrain';
    grp.add(mesh);
    pickTargets.push(mesh);

    const lGeom = new THREE.BufferGeometry();
    const lObj = new THREE.LineSegments(lGeom, new THREE.LineBasicMaterial({ color: 0x94a3b8 }));
    grp.add(lObj);
    valvetrainItems.push({ spec: vt, geom, mesh, lGeom, lObj });
  }

  // ── I. Force / Moment / Contact Vector Arrows ───────────────────────────
  const arrowGroup = new THREE.Group();
  arrowGroup.name = 'Vectors_And_Contacts';
  modelRoot.add(arrowGroup);

  const arrowShaftGeom = new THREE.CylinderGeometry(0.018, 0.018, 0.78, 8);
  arrowShaftGeom.translate(0, 0.39, 0);
  const arrowHeadGeom = new THREE.ConeGeometry(0.055, 0.22, 10);
  arrowHeadGeom.translate(0, 0.89, 0);

  let arrowSys = null;
  if (manifest.arrows) {
    const meta = manifest.arrows.meta || [];
    const maxArrows = Math.max(1, meta.length * 2 + 256);
    const shaftMat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.2 });
    const headMat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.2 });
    const shafts = new THREE.InstancedMesh(arrowShaftGeom, shaftMat, maxArrows);
    const heads = new THREE.InstancedMesh(arrowHeadGeom, headMat, maxArrows * 2);
    shafts.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxArrows * 3), 3);
    heads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxArrows * 6), 3);
    shafts.count = 0;
    heads.count = 0;
    arrowGroup.add(shafts, heads);
    arrowSys = { spec: manifest.arrows, shafts, heads, maxArrows };
  }

  // ── J. CFD 3D Domains ───────────────────────────────────────────────────
  const cfdItems = [];
  const cfdExtrasCatalogue = [];
  for (const cfd of manifest.cfd || []) {
    for (const ex of cfd.extras || []) {
      if (!cfdExtrasCatalogue.some((e) => e.name === ex.name)) cfdExtrasCatalogue.push(ex);
    }
    const grp = getCompGroup(cfd.compId, cfd.name);

    // Wireframe domain & subdomain boxes
    const boxGrp = new THREE.Group();
    const makeWireBox = (lo, sz, colorHex) => {
      const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(sz[0], sz[1], sz[2]));
      const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.5 }));
      l.position.set(lo[0] + sz[0] * 0.5, lo[1] + sz[1] * 0.5, lo[2] + sz[2] * 0.5);
      return l;
    };
    if (cfd.lo && cfd.size) boxGrp.add(makeWireBox(cfd.lo, cfd.size, 0x60a5fa));
    for (const sd of cfd.subdomains || []) {
      if (sd.lo && sd.size) boxGrp.add(makeWireBox(sd.lo, sd.size, 0x94a3b8));
    }
    grp.add(boxGrp);

    // Output 2D plane mesh
    const planeMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.65,
      metalness: 0.0,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: state.cfdSliceAlpha,
    });
    const planeMesh = new THREE.Mesh(new THREE.BufferGeometry(), planeMat);
    planeMesh.name = `${cfd.name || 'CFD'} Plane`;
    grp.add(planeMesh);
    registerDataMesh(planeMesh, planeMat);

    // Volume interactive cut slice
    const sliceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.65,
      metalness: 0.0,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: state.cfdSliceAlpha,
    });
    const sliceMesh = new THREE.Mesh(new THREE.BufferGeometry(), sliceMat);
    sliceMesh.name = `${cfd.name || 'CFD'} Slice`;
    grp.add(sliceMesh);
    registerDataMesh(sliceMesh, sliceMat);

    // Isosurface mesh
    const isoMat = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.25,
      metalness: 0.05,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: state.cfdIsoAlpha,
    });
    const isoMesh = new THREE.Mesh(new THREE.BufferGeometry(), isoMat);
    isoMesh.name = `${cfd.name || 'CFD'} Isosurface`;
    grp.add(isoMesh);
    registerDataMesh(isoMesh, isoMat);

    // Velocity vector InstancedMesh
    const maxVecs = 1200;
    const vecMat = new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.1 });
    const vecShafts = new THREE.InstancedMesh(arrowShaftGeom, vecMat, maxVecs);
    const vecHeads = new THREE.InstancedMesh(arrowHeadGeom, vecMat, maxVecs);
    vecShafts.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecHeads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecShafts.count = 0;
    vecHeads.count = 0;
    grp.add(vecShafts, vecHeads);

    // Streamlines group (TubeGeometry so ray-traceable!)
    const streamGrp = new THREE.Group();
    grp.add(streamGrp);

    // Lagrangian particles
    const maxCfdPts = 4096;
    const ptMat = new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.1 });
    const ptInst = new THREE.InstancedMesh(lowSphereGeom, ptMat, maxCfdPts);
    ptInst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxCfdPts * 3), 3);
    ptInst.count = 0;
    grp.add(ptInst);

    if (cfd.freeSurface) state.cfdShowIso = true;
    cfdItems.push({
      spec: cfd,
      grp,
      boxGrp,
      planeMesh,
      planeMat,
      sliceMesh,
      sliceMat,
      isoMesh,
      isoMat,
      vecShafts,
      vecHeads,
      maxVecs,
      streamGrp,
      ptInst,
      maxCfdPts,
      derivedCache: new Map(), // frameIdx -> { vort, qcrit }
    });
  }

  // ── K. Magnetics 3D Domains ─────────────────────────────────────────────
  const mag3dItems = [];
  for (const m3 of manifest.mag3d || []) {
    const verts = bin.read(m3.verts);
    const tets = bin.read(m3.tets);
    const surfTris = bin.read(m3.surfTris);
    const surfTet = bin.read(m3.surfTet);
    const surfIsAir = bin.read(m3.surfIsAir);
    const elemRegion = bin.read(m3.elemRegion);
    if (!verts) continue;

    const grp = getCompGroup(m3.compId, m3.name);

    const surfMat = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.12,
      side: THREE.DoubleSide,
    });
    const surfMesh = new THREE.Mesh(new THREE.BufferGeometry(), surfMat);
    surfMesh.name = `${m3.name || 'Mag3D'} Surface`;
    grp.add(surfMesh);
    pickTargets.push(surfMesh);
    registerDataMesh(surfMesh, surfMat);

    const sliceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.6,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: state.mag3dSliceAlpha,
    });
    const sliceMesh = new THREE.Mesh(new THREE.BufferGeometry(), sliceMat);
    grp.add(sliceMesh);
    registerDataMesh(sliceMesh, sliceMat);

    const isoMat = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.25,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: state.mag3dIsoAlpha,
    });
    const isoMesh = new THREE.Mesh(new THREE.BufferGeometry(), isoMat);
    grp.add(isoMesh);
    registerDataMesh(isoMesh, isoMat);

    const maxVecs = 900;
    const vecMat = new THREE.MeshStandardMaterial({ roughness: 0.4 });
    const vecShafts = new THREE.InstancedMesh(arrowShaftGeom, vecMat, maxVecs);
    const vecHeads = new THREE.InstancedMesh(arrowHeadGeom, vecMat, maxVecs);
    vecShafts.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecHeads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecShafts.count = 0;
    vecHeads.count = 0;
    grp.add(vecShafts, vecHeads);

    const streamGrp = new THREE.Group();
    grp.add(streamGrp);

    // Coils & Probes
    for (const coil of m3.coils || []) {
      const segs = bin.read(coil.segs);
      if (segs && segs.length >= 6) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(segs), 3));
        const cc = coil.color || [0.85, 0.47, 0.02];
        const lObj = new THREE.LineSegments(
          g,
          new THREE.LineBasicMaterial({ color: new THREE.Color(cc[0], cc[1], cc[2]) })
        );
        grp.add(lObj);
      } else {
        const cPos = coil.center || coil.pos || [0, 0, 0];
        const r = coil.radius || sceneSpan * 0.08;
        const h = coil.length || coil.height || r * 0.8;
        const cMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(r, r, h, 28, 1, true),
          new THREE.MeshPhysicalMaterial({
            color: 0xd97706,
            metalness: 0.82,
            roughness: 0.28,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.6,
          })
        );
        cMesh.position.set(cPos[0], cPos[1], cPos[2]);
        if (coil.axis) {
          const ax = new THREE.Vector3(coil.axis[0], coil.axis[1], coil.axis[2]).normalize();
          cMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax);
        } else {
          cMesh.rotation.x = Math.PI / 2;
        }
        grp.add(cMesh);
      }
    }
    for (const pr of m3.probes || []) {
      const pPos = pr.pos || pr;
      if (Array.isArray(pPos) && pPos.length >= 3) {
        const pDot = new THREE.Mesh(
          new THREE.SphereGeometry(sceneSpan * 0.012, 12, 8),
          new THREE.MeshStandardMaterial({ color: 0xec4899, emissive: 0xec4899, emissiveIntensity: 0.35 })
        );
        pDot.position.set(pPos[0], pPos[1], pPos[2]);
        grp.add(pDot);
      }
    }

    // Domain bounds for slice positioning
    let bMin = [Infinity, Infinity, Infinity];
    let bMax = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < verts.length; i += 3) {
      for (let a = 0; a < 3; a++) {
        if (verts[i + a] < bMin[a]) bMin[a] = verts[i + a];
        if (verts[i + a] > bMax[a]) bMax[a] = verts[i + a];
      }
    }

    mag3dItems.push({
      spec: m3,
      verts,
      tets,
      surfTris,
      surfTet,
      surfIsAir,
      elemRegion,
      bMin,
      bMax,
      grp,
      surfMesh,
      surfMat,
      sliceMesh,
      sliceMat,
      isoMesh,
      isoMat,
      vecShafts,
      vecHeads,
      maxVecs,
      streamGrp,
    });
  }

  // ── L. Magnetics 2D / Axisymmetric & Devices ────────────────────────────
  const mag2dItems = [];
  for (const m2 of manifest.mag2d || []) {
    const nodes = bin.read(m2.nodes);
    const tris = bin.read(m2.tris);
    const elemRegion = bin.read(m2.elemRegion);
    if (!nodes || !tris) continue;

    const grp = getCompGroup(m2.compId, m2.name);
    const motionGrp = new THREE.Group();
    grp.add(motionGrp);

    const origin = m2.origin || [0, 0, 0];
    const uAxis = m2.uAxis || [1, 0, 0];
    const vAxis = m2.vAxis || [0, 1, 0];
    const axAxis = m2.axis || [0, 0, 1];
    const toWorld = (u, v) => [
      origin[0] + u * uAxis[0] + v * vAxis[0],
      origin[1] + u * uAxis[1] + v * vAxis[1],
      origin[2] + u * uAxis[2] + v * vAxis[2],
    ];

    const fieldMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.55,
      metalness: 0.05,
      side: THREE.DoubleSide,
    });
    const fieldMesh = new THREE.Mesh(new THREE.BufferGeometry(), fieldMat);
    fieldMesh.name = `${m2.name || 'Mag2D'} Field`;
    motionGrp.add(fieldMesh);
    pickTargets.push(fieldMesh);
    registerDataMesh(fieldMesh, fieldMat);

    // 3D extruded walls (planar) or 270-degree cutaway shell (axisymmetric) for non-air regions
    const shellMat = new THREE.MeshPhysicalMaterial({
      color: 0x64748b,
      roughness: 0.35,
      metalness: 0.65,
      transparent: true,
      opacity: 0.42,
      side: THREE.DoubleSide,
    });
    const shellMesh = new THREE.Mesh(new THREE.BufferGeometry(), shellMat);
    motionGrp.add(shellMesh);

    const contourObj = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.72 })
    );
    motionGrp.add(contourObj);

    const maxVecs = 600;
    const vecMat = new THREE.MeshStandardMaterial({ roughness: 0.4 });
    const vecShafts = new THREE.InstancedMesh(arrowShaftGeom, vecMat, maxVecs);
    const vecHeads = new THREE.InstancedMesh(arrowHeadGeom, vecMat, maxVecs);
    vecShafts.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecHeads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(maxVecs * 3), 3);
    vecShafts.count = 0;
    vecHeads.count = 0;
    motionGrp.add(vecShafts, vecHeads);

    // Build static non-air 3D context geometry
    const regionIsAir = m2.regionIsAir || [];
    const nTris = Math.floor(tris.length / 3);
    const shellPos = [];
    if (m2.axisymmetric) {
      // 270-degree revolved cutaway of boundary edges or non-air triangle outlines
      const bEdges = bin.read(m2.boundaryEdges);
      const nSegAz = 36;
      const sweep = Math.PI * 1.5;
      const ox = origin[0], oy = origin[1], oz = origin[2];
      // Build orthonormal basis around axis
      const aV = new THREE.Vector3(axAxis[0], axAxis[1], axAxis[2]).normalize();
      const uV = new THREE.Vector3(uAxis[0], uAxis[1], uAxis[2]).normalize();
      const wV = new THREE.Vector3().crossVectors(aV, uV).normalize();

      const revPt = (r, z, ang) => {
        const ca = Math.cos(ang), sa = Math.sin(ang);
        return [
          ox + z * aV.x + r * (ca * uV.x + sa * wV.x),
          oy + z * aV.y + r * (ca * uV.y + sa * wV.y),
          oz + z * aV.z + r * (ca * uV.z + sa * wV.z),
        ];
      };

      if (bEdges && bEdges.length >= 2) {
        const isFloatCoords = bEdges instanceof Float32Array;
        const step = isFloatCoords ? 4 : 2;
        for (let e = 0; e + step <= bEdges.length; e += step) {
          let r0, z0, r1, z1;
          if (isFloatCoords) {
            r0 = Math.abs(bEdges[e]); z0 = bEdges[e + 1];
            r1 = Math.abs(bEdges[e + 2]); z1 = bEdges[e + 3];
          } else {
            const i0 = bEdges[e], i1 = bEdges[e + 1];
            r0 = Math.abs(nodes[i0 * 2]); z0 = nodes[i0 * 2 + 1];
            r1 = Math.abs(nodes[i1 * 2]); z1 = nodes[i1 * 2 + 1];
          }
          for (let s = 0; s < nSegAz; s++) {
            const a0 = (s / nSegAz) * sweep + Math.PI * 0.25;
            const a1 = ((s + 1) / nSegAz) * sweep + Math.PI * 0.25;
            const p00 = revPt(r0, z0, a0), p10 = revPt(r1, z1, a0);
            const p01 = revPt(r0, z0, a1), p11 = revPt(r1, z1, a1);
            shellPos.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
          }
        }
      }
    } else if (m2.depth && m2.depth > 0) {
      const halfD = m2.depth * 0.5;
      const nx = axAxis[0] * halfD, ny = axAxis[1] * halfD, nz = axAxis[2] * halfD;
      for (let t = 0; t < nTris; t++) {
        const reg = elemRegion ? elemRegion[t] : 0;
        if (regionIsAir[reg]) continue;
        const i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
        const a = toWorld(nodes[i0 * 2], nodes[i0 * 2 + 1]);
        const b = toWorld(nodes[i1 * 2], nodes[i1 * 2 + 1]);
        const c = toWorld(nodes[i2 * 2], nodes[i2 * 2 + 1]);
        // Back face extruded by -depth
        shellPos.push(
          a[0] - nx, a[1] - ny, a[2] - nz,
          c[0] - nx, c[1] - ny, c[2] - nz,
          b[0] - nx, b[1] - ny, b[2] - nz
        );
      }
    }
    if (shellPos.length >= 9) {
      shellMesh.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(shellPos), 3));
      shellMesh.geometry.computeVertexNormals();
    } else {
      shellMesh.visible = false;
    }

    mag2dItems.push({
      spec: m2,
      nodes,
      tris,
      elemRegion,
      toWorld,
      origin,
      axAxis,
      uAxis,
      vAxis,
      motionGrp,
      fieldMesh,
      contourObj,
      vecShafts,
      vecHeads,
      maxVecs,
    });
  }

  // Magnetics anchored devices (solenoid / actuator)
  const magDeviceItems = [];
  for (const dev of manifest.magDevices || []) {
    const grp = getCompGroup(dev.compId, dev.name);
    const devRoot = new THREE.Group();
    const anchor = dev.anchor || [0, 0, 0];
    const ax = new THREE.Vector3(...(dev.axis || [0, 0, 1])).normalize();
    devRoot.position.set(anchor[0], anchor[1], anchor[2]);
    devRoot.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax);
    grp.add(devRoot);

    const r = dev.radius || sceneSpan * 0.08;
    const L = dev.length || r * 2.5;

    const sleeve = new THREE.Mesh(
      new THREE.CylinderGeometry(r * 1.15, r * 1.15, L, 28, 1, true),
      new THREE.MeshPhysicalMaterial({
        color: 0x94a3b8,
        metalness: 0.5,
        roughness: 0.25,
        transparent: true,
        opacity: 0.35,
        side: THREE.DoubleSide,
      })
    );
    const coilMat = new THREE.MeshPhysicalMaterial({
      color: 0xd97706,
      metalness: 0.78,
      roughness: 0.26,
      emissive: new THREE.Color(0xf97316),
      emissiveIntensity: 0.2,
    });
    const coil = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.95, r * 0.95, L * 0.75, 28), coilMat);
    const plunger = new THREE.Mesh(
      new THREE.CylinderGeometry(r * 0.52, r * 0.52, L * 0.95, 24),
      new THREE.MeshPhysicalMaterial({ color: 0x64748b, metalness: 0.85, roughness: 0.25 })
    );

    // 4 Dipole flux loops around coil
    const fluxGrp = new THREE.Group();
    const fluxMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.3,
      roughness: 0.4,
    });
    for (let k = 0; k < 4; k++) {
      const ang = (k / 4) * Math.PI * 2;
      const pts = [];
      for (let s = 0; s <= 24; s++) {
        const th = (s / 24) * Math.PI * 2;
        const rr = r * 0.65 + r * 0.95 * Math.pow(Math.sin(th * 0.5), 2);
        const yy = L * 0.72 * Math.cos(th);
        pts.push(new THREE.Vector3(rr * Math.cos(ang), yy, rr * Math.sin(ang)));
      }
      const curve = new THREE.CatmullRomCurve3(pts, true);
      fluxGrp.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 32, r * 0.03, 6, true), fluxMat));
    }

    // EM force arrow
    const forceArrow = new THREE.Group();
    const fShaft = new THREE.Mesh(arrowShaftGeom, new THREE.MeshStandardMaterial({ color: 0xef4444 }));
    const fHead = new THREE.Mesh(arrowHeadGeom, new THREE.MeshStandardMaterial({ color: 0xef4444 }));
    forceArrow.add(fShaft, fHead);
    forceArrow.position.y = L * 0.55;

    devRoot.add(sleeve, coil, plunger, fluxGrp, forceArrow);
    magDeviceItems.push({ spec: dev, r, L, coilMat, plunger, fluxMat, forceArrow });
  }

  // ── M. Rocket Nozzles 3D ────────────────────────────────────────────────
  const nozzleItems = [];
  for (const nz of manifest.nozzles || []) {
    const xArr = bin.read(nz.x);
    const rWall = bin.read(nz.rWall);
    const eta = bin.read(nz.eta);
    if (!xArr || !rWall) continue;

    const grp = getCompGroup(nz.compId, nz.name);
    const nozRoot = new THREE.Group();
    const throat = nz.throatPos || [0, 0, 0];
    const ax = new THREE.Vector3(...(nz.axis || [1, 0, 0])).normalize();
    const refDir = new THREE.Vector3(...(nz.refDir || [0, 0, 1])).normalize();
    // Orthonormal frame: local +X = axis, local +Y = refDir orthogonalized, local +Z = axis x refDir
    const uY = refDir.clone().addScaledVector(ax, -refDir.dot(ax));
    if (uY.lengthSq() < 1e-8) uY.set(0, 1, 0);
    uY.normalize();
    const uZ = new THREE.Vector3().crossVectors(ax, uY).normalize();
    const basisMat = new THREE.Matrix4().makeBasis(ax, uY, uZ);
    nozRoot.position.set(throat[0], throat[1], throat[2]);
    nozRoot.quaternion.setFromRotationMatrix(basisMat);
    grp.add(nozRoot);

    // Revolved nozzle wall (48 azimuthal segments)
    const ni = nz.ni || xArr.length;
    const nAz = 48;
    const xThroat = nz.xThroat || 0;
    const wallPos = new Float32Array(ni * (nAz + 1) * 3);
    const wallCol = new Float32Array(ni * (nAz + 1) * 3).fill(0.75);
    for (let i = 0; i < ni; i++) {
      const lx = xArr[i] - xThroat;
      const lr = rWall[i];
      for (let a = 0; a <= nAz; a++) {
        const th = (a / nAz) * Math.PI * 2;
        const vi = (i * (nAz + 1) + a) * 3;
        wallPos[vi] = lx;
        wallPos[vi + 1] = lr * Math.cos(th);
        wallPos[vi + 2] = lr * Math.sin(th);
      }
    }
    const wallIdx = new Uint32Array((ni - 1) * nAz * 6);
    let wp = 0;
    for (let i = 0; i < ni - 1; i++) {
      for (let a = 0; a < nAz; a++) {
        const v00 = i * (nAz + 1) + a;
        const v10 = (i + 1) * (nAz + 1) + a;
        const v01 = v00 + 1;
        const v11 = v10 + 1;
        wallIdx[wp++] = v00; wallIdx[wp++] = v10; wallIdx[wp++] = v11;
        wallIdx[wp++] = v00; wallIdx[wp++] = v11; wallIdx[wp++] = v01;
      }
    }
    const wallGeom = new THREE.BufferGeometry();
    wallGeom.setAttribute('position', new THREE.BufferAttribute(wallPos, 3));
    wallGeom.setAttribute('color', new THREE.BufferAttribute(wallCol, 3));
    wallGeom.setIndex(new THREE.BufferAttribute(wallIdx, 1));
    wallGeom.computeVertexNormals();
    const wallMat = new THREE.MeshPhysicalMaterial({
      color: 0xb0b8c4,
      metalness: 0.78,
      roughness: 0.28,
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
    });
    const wallMesh = new THREE.Mesh(wallGeom, wallMat);
    wallMesh.name = `${nz.name || 'Nozzle'} Wall`;
    nozRoot.add(wallMesh);

    // Interactive azimuthal meridional slice plane
    const sliceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.55,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    const sliceMesh = new THREE.Mesh(new THREE.BufferGeometry(), sliceMat);
    sliceMesh.name = `${nz.name || 'Nozzle'} Meridional Slice`;
    nozRoot.add(sliceMesh);
    registerDataMesh(sliceMesh, sliceMat);

    nozzleItems.push({
      spec: nz,
      xArr,
      rWall,
      eta,
      ni,
      niExt: nz.niExt || ni,
      nj: nz.nj || (eta ? eta.length : 1),
      xThroat,
      nAz,
      nozRoot,
      wallGeom,
      wallCol,
      wallMat,
      wallMesh,
      sliceMesh,
    });
  }

  // ── N. WBM / Acoustic Complex Fields ────────────────────────────────────
  const wbmItems = [];
  for (const wb of manifest.wbmFields || []) {
    const verts = bin.read(wb.verts);
    const tris = bin.read(wb.tris);
    const kinds = bin.read(wb.kinds);
    if (!verts || !tris) continue;

    const grp = getCompGroup(wb.compId, wb.name);
    const cutTris = [];
    const bndTris = [];
    const nT = Math.floor(tris.length / 3);
    for (let t = 0; t < nT; t++) {
      const k = kinds ? kinds[t] : 0;
      const dst = k === 1 ? bndTris : cutTris;
      dst.push(tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2]);
    }

    const nV = Math.floor(verts.length / 3);
    const sharedPosAttr = new THREE.BufferAttribute(new Float32Array(verts), 3);
    const sharedColArr = new Float32Array(nV * 3).fill(1);
    const sharedColAttr = new THREE.BufferAttribute(sharedColArr, 3);

    const makeSub = (idxArr, transparent, opacity) => {
      if (!idxArr.length) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', sharedPosAttr);
      g.setAttribute('color', sharedColAttr);
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(idxArr), 1));
      g.computeVertexNormals();
      const m = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.55,
        metalness: 0.05,
        side: THREE.DoubleSide,
        transparent,
        opacity,
      });
      const mesh = new THREE.Mesh(g, m);
      mesh.name = wb.name || 'WBM Field';
      grp.add(mesh);
      pickTargets.push(mesh);
      registerDataMesh(mesh, m);
      return { mesh, mat: m };
    };

    const cutObj = makeSub(cutTris, true, state.wbmPlaneAlpha);
    const bndObj = makeSub(bndTris, false, 1.0);

    const lines = bin.read(wb.lines);
    if (lines && lines.length >= 6) {
      const lg = new THREE.BufferGeometry();
      lg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(lines), 3));
      grp.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x94a3b8 })));
    }
    const pts = bin.read(wb.points);
    if (pts && pts.length >= 3) {
      for (let i = 0; i < pts.length; i += 3) {
        const dot = new THREE.Mesh(
          new THREE.SphereGeometry(sceneSpan * 0.012, 10, 8),
          new THREE.MeshStandardMaterial({ color: 0xf43f5e })
        );
        dot.position.set(pts[i], pts[i + 1], pts[i + 2]);
        grp.add(dot);
      }
    }

    wbmItems.push({
      spec: wb,
      nV,
      sharedColArr,
      sharedColAttr,
      cutObj,
      bndObj,
      curVals: new Float32Array(nV),
    });
  }

  // ── Shared Transform Temporaries (zero allocation per frame) ────────────
  const _m4 = new THREE.Matrix4();
  const _vA = new THREE.Vector3();
  const _vB = new THREE.Vector3();
  const _vDir = new THREE.Vector3();
  const _vMid = new THREE.Vector3();
  const _vScl = new THREE.Vector3();
  const _qA = new THREE.Quaternion();
  const _qB = new THREE.Quaternion();
  const _yUp = new THREE.Vector3(0, 1, 0);
  const _col = new THREE.Color();
  const _rgb = [0, 0, 0];

  function orientCylinderBetween(mesh, ax, ay, az, bx, by, bz, r) {
    _vA.set(ax, ay, az);
    _vB.set(bx, by, bz);
    _vDir.subVectors(_vB, _vA);
    const len = _vDir.length();
    if (len < 1e-9) {
      mesh.visible = false;
      return;
    }
    mesh.visible = true;
    mesh.position.addVectors(_vA, _vB).multiplyScalar(0.5);
    _vDir.divideScalar(len);
    mesh.quaternion.setFromUnitVectors(_yUp, _vDir);
    mesh.scale.set(r, len, r);
  }

  function composeArrowMatrix(ox, oy, oz, dx, dy, dz, len, radScale) {
    _vDir.set(dx, dy, dz);
    const mag = _vDir.length();
    if (mag < 1e-12 || len < 1e-9) return false;
    _vDir.divideScalar(mag);
    _qA.setFromUnitVectors(_yUp, _vDir);
    _vMid.set(ox, oy, oz);
    _vScl.set(len * radScale, len, len * radScale);
    _m4.compose(_vMid, _qA, _vScl);
    return true;
  }

  // ── Update Functions for Every Domain ───────────────────────────────────

  function updateRigidBodies(fi, alpha) {
    const hasModes = manifest.modes && manifest.modes.length > 0;
    const hasHarm = manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length > 0;

    if (hasModes) {
      const mode = manifest.modes[Math.min(state.modeIdx, manifest.modes.length - 1)];
      const nMF = Math.max(1, mode.nFrames || 1);
      const frac = state.modeAnimate ? ((state.phase / (Math.PI * 2)) % 1 + 1) % 1 : 0.25;
      const mf = Math.min(nMF - 1, Math.floor(frac * nMF));
      const amp = (nMF > 1 ? 1.0 : (state.modeAnimate ? Math.sin(state.phase) : 1.0)) * state.modeScale;
      const isArr = Array.isArray(mode.bodyPoses);
      const flatPoses = !isArr ? bin.read(mode.bodyPoses) : null;
      for (let i = 0; i < bodyItems.length; i++) {
        const b = bodyItems[i];
        const bp = isArr ? bin.read(mode.bodyPoses[i]) : flatPoses;
        const o = isArr ? mf * 7 : i * 7;
        if (bp && o + 7 <= bp.length) {
          b.mesh.position.set(
            b.restPos.x + amp * (bp[o] - b.restPos.x),
            b.restPos.y + amp * (bp[o + 1] - b.restPos.y),
            b.restPos.z + amp * (bp[o + 2] - b.restPos.z)
          );
          _qB.set(bp[o + 4], bp[o + 5], bp[o + 6], bp[o + 3]).normalize();
          b.mesh.quaternion.copy(b.restQuat).slerp(_qB, Math.max(-1, Math.min(1, amp)));
        }
      }
      return;
    }

    if (hasHarm) {
      const pf = manifest.harmonics.perFreq[Math.min(state.harmFreqIdx, manifest.harmonics.perFreq.length - 1)];
      const bRe = pf ? bin.read(pf.bodyRe) : null;
      const bIm = pf ? bin.read(pf.bodyIm) : null;
      const cph = Math.cos(state.phase);
      const sph = Math.sin(state.phase);
      for (let i = 0; i < bodyItems.length; i++) {
        const b = bodyItems[i];
        if (bRe && (i + 1) * 6 <= bRe.length) {
          const o = i * 6;
          const dx = bRe[o] * cph - (bIm ? bIm[o] * sph : 0);
          const dy = bRe[o + 1] * cph - (bIm ? bIm[o + 1] * sph : 0);
          const dz = bRe[o + 2] * cph - (bIm ? bIm[o + 2] * sph : 0);
          const rx = bRe[o + 3] * cph - (bIm ? bIm[o + 3] * sph : 0);
          const ry = bRe[o + 4] * cph - (bIm ? bIm[o + 4] * sph : 0);
          const rz = bRe[o + 5] * cph - (bIm ? bIm[o + 5] * sph : 0);
          b.mesh.position.set(
            b.restPos.x + state.harmScale * dx,
            b.restPos.y + state.harmScale * dy,
            b.restPos.z + state.harmScale * dz
          );
          _qB.setFromEuler(new THREE.Euler(rx * state.harmScale, ry * state.harmScale, rz * state.harmScale));
          b.mesh.quaternion.copy(b.restQuat).multiply(_qB);
        }
      }
      return;
    }

    for (let i = 0; i < bodyItems.length; i++) {
      const b = bodyItems[i];
      if (!b.poses || b.nPoseFrames === 0) continue;
      const f0 = Math.min(b.nPoseFrames - 1, fi);
      const f1 = Math.min(b.nPoseFrames - 1, fi + 1);
      const o0 = f0 * 7;
      const o1 = f1 * 7;
      if (f0 === f1 || alpha <= 1e-4) {
        b.mesh.position.set(b.poses[o0], b.poses[o0 + 1], b.poses[o0 + 2]);
        b.mesh.quaternion.set(b.poses[o0 + 4], b.poses[o0 + 5], b.poses[o0 + 6], b.poses[o0 + 3]).normalize();
      } else {
        b.mesh.position.set(
          b.poses[o0] + (b.poses[o1] - b.poses[o0]) * alpha,
          b.poses[o0 + 1] + (b.poses[o1 + 1] - b.poses[o0 + 1]) * alpha,
          b.poses[o0 + 2] + (b.poses[o1 + 2] - b.poses[o0 + 2]) * alpha
        );
        _qA.set(b.poses[o0 + 4], b.poses[o0 + 5], b.poses[o0 + 6], b.poses[o0 + 3]).normalize();
        _qB.set(b.poses[o1 + 4], b.poses[o1 + 5], b.poses[o1 + 6], b.poses[o1 + 3]).normalize();
        b.mesh.quaternion.copy(_qA).slerp(_qB, alpha);
      }
    }
  }

  function updateFeMeshes(fi, colorbarsOut) {
    if (!feItems.length) return;
    const hasModes = manifest.modes && manifest.modes.length > 0;
    const hasHarm = manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length > 0;

    let cbLabel = '';
    let cbUnit = '';
    let cbMin = Infinity;
    let cbMax = -Infinity;
    let cbSigned = false;
    let cbCmap = state.colormap;

    // First pass: update vertex positions and gather active scalar arrays
    const perItemVals = new Array(feItems.length).fill(null);

    for (let idx = 0; idx < feItems.length; idx++) {
      const fe = feItems[idx];
      const { refPos, curPos, nVerts } = fe;

      if (hasModes) {
        const mode = manifest.modes[Math.min(state.modeIdx, manifest.modes.length - 1)];
        const mRef = Array.isArray(mode.feFramePos) ? mode.feFramePos[idx] : mode.feFramePos;
        const mPos = bin.read(mRef);
        const nMF = Math.max(1, mode.nFrames || (mPos ? Math.floor(mPos.length / Math.max(1, nVerts * 3)) : 1));
        const frac = state.modeAnimate ? ((state.phase / (Math.PI * 2)) % 1 + 1) % 1 : 0.25;
        const mf = Math.min(nMF - 1, Math.floor(frac * nMF));
        const fOff = mf * nVerts * 3;
        const amp = (nMF > 1 ? 1.0 : (state.modeAnimate ? Math.sin(state.phase) : 1.0)) * state.modeScale;
        const dispVals = new Float32Array(nVerts);
        for (let v = 0; v < nVerts; v++) {
          const j = v * 3;
          const mj = fOff + j;
          const dx = mPos && mPos.length >= mj + 3 ? mPos[mj] - refPos[j] : 0;
          const dy = mPos && mPos.length >= mj + 3 ? mPos[mj + 1] - refPos[j + 1] : 0;
          const dz = mPos && mPos.length >= mj + 3 ? mPos[mj + 2] - refPos[j + 2] : 0;
          curPos[j] = refPos[j] + amp * dx;
          curPos[j + 1] = refPos[j + 1] + amp * dy;
          curPos[j + 2] = refPos[j + 2] + amp * dz;
          dispVals[v] = Math.hypot(dx, dy, dz) * Math.abs(amp);
        }
        perItemVals[idx] = dispVals;
        cbLabel = 'Mode Shape |u|';
        cbUnit = 'm';
        const [lo, hi] = computeMinMax(dispVals, false);
        cbMin = Math.min(cbMin, lo);
        cbMax = Math.max(cbMax, hi);
      } else if (hasHarm) {
        const pf = manifest.harmonics.perFreq[Math.min(state.harmFreqIdx, manifest.harmonics.perFreq.length - 1)];
        const getArr = (prop) => {
          if (!pf || !pf[prop]) return null;
          return bin.read(Array.isArray(pf[prop]) ? pf[prop][idx] : pf[prop]);
        };
        const pRe = getArr('fePosRe');
        const pIm = getArr('fePosIm');
        const cph = Math.cos(state.phase);
        const sph = Math.sin(state.phase);
        const defScale = state.harmScale;

        for (let v = 0; v < nVerts; v++) {
          const j = v * 3;
          const dx = (pRe ? pRe[j] : 0) * cph - (pIm ? pIm[j] : 0) * sph;
          const dy = (pRe ? pRe[j + 1] : 0) * cph - (pIm ? pIm[j + 1] : 0) * sph;
          const dz = (pRe ? pRe[j + 2] : 0) * cph - (pIm ? pIm[j + 2] : 0) * sph;
          curPos[j] = refPos[j] + defScale * dx;
          curPos[j + 1] = refPos[j + 1] + defScale * dy;
          curPos[j + 2] = refPos[j + 2] + defScale * dz;
        }

        if (state.harmField !== 'none') {
          const vals = new Float32Array(nVerts);
          const qty = state.harmHoldAmp && state.harmAnimate ? 'mag' : state.harmQty;
          const evalComplex = (re, im) => {
            if (qty === 'mag') return Math.hypot(re, im);
            if (qty === 'phase') return Math.atan2(im, re);
            if (qty === 'imag') return re * sph + im * cph;
            return re * cph - im * sph;
          };
          if (state.harmField === 'disp' && pRe) {
            cbLabel = `Harmonic u (${state.harmComp})`;
            cbUnit = qty === 'phase' ? 'rad' : 'm';
            for (let v = 0; v < nVerts; v++) {
              const j = v * 3;
              if (state.harmComp === 'x') vals[v] = evalComplex(pRe[j], pIm ? pIm[j] : 0);
              else if (state.harmComp === 'y') vals[v] = evalComplex(pRe[j + 1], pIm ? pIm[j + 1] : 0);
              else if (state.harmComp === 'z') vals[v] = evalComplex(pRe[j + 2], pIm ? pIm[j + 2] : 0);
              else {
                const ux = evalComplex(pRe[j], pIm ? pIm[j] : 0);
                const uy = evalComplex(pRe[j + 1], pIm ? pIm[j + 1] : 0);
                const uz = evalComplex(pRe[j + 2], pIm ? pIm[j + 2] : 0);
                vals[v] = Math.hypot(ux, uy, uz);
              }
            }
          } else {
            const pair =
              state.harmField === 'stress'
                ? ['feStressRe', 'feStressIm', 'Harmonic Stress', 'Pa']
                : state.harmField === 'temp'
                  ? ['feTempRe', 'feTempIm', 'Harmonic Temp', 'K']
                  : ['feScalarRe', 'feScalarIm', 'Harmonic Scalar', ''];
            const sRe = getArr(pair[0]);
            const sIm = getArr(pair[1]);
            cbLabel = pair[2];
            cbUnit = qty === 'phase' ? 'rad' : pair[3];
            if (sRe) {
              for (let v = 0; v < nVerts; v++) {
                vals[v] = evalComplex(sRe[v] || 0, sIm ? sIm[v] || 0 : 0);
              }
            }
          }
          cbSigned = qty === 'real' || qty === 'imag';
          if (qty === 'phase') {
            cbCmap = 'phase';
            cbMin = -Math.PI;
            cbMax = Math.PI;
          } else {
            if (cbSigned) cbCmap = 'diverging';
            const [lo, hi] = computeMinMax(vals, cbSigned);
            cbMin = Math.min(cbMin, lo);
            cbMax = Math.max(cbMax, hi);
          }
          perItemVals[idx] = vals;
        }
      } else {
        // Standard transient / static FE mesh
        const fPos = bin.readFrame(fe.spec.framePos, fi, nVerts * 3);
        const s = state.dispScale;
        if (fPos && fPos.length >= nVerts * 3) {
          for (let j = 0; j < nVerts * 3; j++) {
            curPos[j] = refPos[j] + s * (fPos[j] - refPos[j]);
          }
        } else {
          curPos.set(refPos);
        }

        if (state.feField === 'disp') {
          const dVals = new Float32Array(nVerts);
          if (fPos && fPos.length >= nVerts * 3) {
            for (let v = 0; v < nVerts; v++) {
              const j = v * 3;
              dVals[v] = Math.hypot(fPos[j] - refPos[j], fPos[j + 1] - refPos[j + 1], fPos[j + 2] - refPos[j + 2]);
            }
          }
          perItemVals[idx] = dVals;
          cbLabel = 'Displacement |u|';
          cbUnit = 'm';
          const [lo, hi] = computeMinMax(dVals, false);
          cbMin = Math.min(cbMin, lo);
          cbMax = Math.max(cbMax, hi);
        } else if (state.feField !== 'none') {
          const scSpec = (fe.spec.scalars || []).find((x) => x.key === state.feField);
          if (scSpec) {
            const raw = bin.readFrame(scSpec.values, fi, nVerts);
            if (raw && raw.length >= nVerts) {
              perItemVals[idx] = raw;
            } else if (raw && fe.tris && raw.length === Math.floor(fe.tris.length / 3)) {
              // Element-wise scalar averaged to vertices
              const vSum = new Float32Array(nVerts);
              const vCnt = new Uint16Array(nVerts);
              const nT = raw.length;
              for (let t = 0; t < nT; t++) {
                const val = raw[t];
                const a = fe.tris[t * 3], b = fe.tris[t * 3 + 1], c = fe.tris[t * 3 + 2];
                vSum[a] += val; vCnt[a]++;
                vSum[b] += val; vCnt[b]++;
                vSum[c] += val; vCnt[c]++;
              }
              for (let v = 0; v < nVerts; v++) vSum[v] = vCnt[v] ? vSum[v] / vCnt[v] : 0;
              perItemVals[idx] = vSum;
            }
            const cat = feScalarCatalogue.get(state.feField);
            cbLabel = (cat && cat.label) || scSpec.label || scSpec.key;
            cbUnit = (cat && cat.unit) || scSpec.unit || '';
            cbSigned = !!(cat ? cat.signed : scSpec.signed);
            if (cat && Number.isFinite(cat.min) && Number.isFinite(cat.max) && cat.max > cat.min) {
              cbMin = cat.min;
              cbMax = cat.max;
            } else if (perItemVals[idx]) {
              const [lo, hi] = computeMinMax(perItemVals[idx], cbSigned);
              cbMin = Math.min(cbMin, lo);
              cbMax = Math.max(cbMax, hi);
            }
          }
        }
      }
    }

    if (!Number.isFinite(cbMin) || !Number.isFinite(cbMax)) {
      cbMin = 0;
      cbMax = 1;
    }
    if (cbSigned) {
      const m = Math.max(Math.abs(cbMin), Math.abs(cbMax), 1e-12);
      cbMin = -m;
      cbMax = m;
    } else if (cbMax - cbMin < 1e-12) {
      cbMax = cbMin + 1e-12;
    }
    const invSpan = 1 / (cbMax - cbMin);
    const hasScalar = perItemVals.some((v) => v !== null);
    if (hasScalar && cbLabel) {
      colorbarsOut.push({
        label: cbLabel,
        unit: cbUnit,
        min: cbMin,
        max: cbMax,
        cmap: cbCmap,
      });
    }

    // Second pass: write positions, smooth normals, vertex colors, and 1D beam instances
    for (let idx = 0; idx < feItems.length; idx++) {
      const fe = feItems[idx];
      const vals = perItemVals[idx];
      const { curPos, colArr, nVerts } = fe;

      fe.hasActiveScalar = !!vals;
      fe.activeScalarLabel = cbLabel;
      fe.activeScalarUnit = cbUnit;

      if (vals) {
        fe.curScalarPerVert.set(vals.subarray(0, nVerts));
        for (let v = 0; v < nVerts; v++) {
          const t = (vals[v] - cbMin) * invSpan;
          evalColormapLinear(cbCmap, t, _rgb);
          colArr[v * 3] = _rgb[0];
          colArr[v * 3 + 1] = _rgb[1];
          colArr[v * 3 + 2] = _rgb[2];
        }
      } else {
        const bc = fe.baseColor;
        const lr = srgbToLinear(bc[0]), lg = srgbToLinear(bc[1]), lb = srgbToLinear(bc[2]);
        for (let v = 0; v < nVerts; v++) {
          colArr[v * 3] = lr;
          colArr[v * 3 + 1] = lg;
          colArr[v * 3 + 2] = lb;
        }
      }

      if (fe.triGeom) {
        fe.triGeom.attributes.position.needsUpdate = true;
        fe.triGeom.attributes.color.needsUpdate = true;
        fe.triGeom.computeVertexNormals();
        if (fe.triMat) {
          fe.triMat.vertexColors = !!vals;
          fe.triMat.color.setHex(vals ? 0xffffff : 0xffffff);
          if (!vals) {
            fe.triMat.color.setRGB(fe.baseColor[0], fe.baseColor[1], fe.baseColor[2]);
          }
          fe.triMat.needsUpdate = true;
        }
        if (fe.wireObj && state.wireframe) {
          fe.wireObj.geometry.dispose();
          fe.wireObj.geometry = new THREE.WireframeGeometry(fe.triGeom);
        }
      }

      if (fe.beamInst && fe.lines) {
        const radius = fe.spec.lineRadius || sceneSpan * 0.008;
        for (let s = 0; s < fe.nSegs; s++) {
          const a = fe.lines[s * 2], b = fe.lines[s * 2 + 1];
          _vA.set(curPos[a * 3], curPos[a * 3 + 1], curPos[a * 3 + 2]);
          _vB.set(curPos[b * 3], curPos[b * 3 + 1], curPos[b * 3 + 2]);
          _vDir.subVectors(_vB, _vA);
          const len = Math.max(1e-7, _vDir.length());
          _vDir.divideScalar(len);
          _vMid.addVectors(_vA, _vB).multiplyScalar(0.5);
          _qA.setFromUnitVectors(_yUp, _vDir);
          _vScl.set(1, len, 1);
          _m4.compose(_vMid, _qA, _vScl);
          fe.beamInst.setMatrixAt(s, _m4);
          if (vals) {
            const t = (0.5 * (vals[a] + vals[b]) - cbMin) * invSpan;
            evalColormapLinear(cbCmap, t, _rgb);
            _col.setRGB(_rgb[0], _rgb[1], _rgb[2]);
          } else {
            _col.setRGB(fe.baseColor[0], fe.baseColor[1], fe.baseColor[2]);
          }
          fe.beamInst.setColorAt(s, _col);
        }
        fe.beamInst.instanceMatrix.needsUpdate = true;
        if (fe.beamInst.instanceColor) fe.beamInst.instanceColor.needsUpdate = true;
      } else if (fe.beamLines && fe.lines) {
        const lp = fe.beamLines.geometry.attributes.position.array;
        const lc = fe.beamLines.geometry.attributes.color.array;
        for (let s = 0; s < fe.nSegs; s++) {
          const a = fe.lines[s * 2], b = fe.lines[s * 2 + 1];
          lp[s * 6] = curPos[a * 3]; lp[s * 6 + 1] = curPos[a * 3 + 1]; lp[s * 6 + 2] = curPos[a * 3 + 2];
          lp[s * 6 + 3] = curPos[b * 3]; lp[s * 6 + 4] = curPos[b * 3 + 1]; lp[s * 6 + 5] = curPos[b * 3 + 2];
          lc[s * 6] = colArr[a * 3]; lc[s * 6 + 1] = colArr[a * 3 + 1]; lc[s * 6 + 2] = colArr[a * 3 + 2];
          lc[s * 6 + 3] = colArr[b * 3]; lc[s * 6 + 4] = colArr[b * 3 + 1]; lc[s * 6 + 5] = colArr[b * 3 + 2];
        }
        fe.beamLines.geometry.attributes.position.needsUpdate = true;
        fe.beamLines.geometry.attributes.color.needsUpdate = true;
      }
    }
  }

  function updateTerrains(fi) {
    for (const tr of terrainItems) {
      if (!tr.spec.frameHeights) continue;
      const fh = bin.readFrame(tr.spec.frameHeights, fi, tr.nx * tr.ny);
      if (!fh || fh.length < tr.nx * tr.ny) continue;
      let maxSink = 1e-4;
      for (let i = 0; i < tr.nx * tr.ny; i++) {
        const sink = Math.max(0, tr.baseH[i] - fh[i]);
        if (sink > maxSink) maxSink = sink;
      }
      for (let i = 0; i < tr.nx * tr.ny; i++) {
        tr.pos[i * 3 + 2] = fh[i];
        const sFrac = Math.min(1, Math.max(0, tr.baseH[i] - fh[i]) / maxSink);
        // Soil darkens & warms subtly in rutted tracks
        tr.col[i * 3] = 0.44 - 0.16 * sFrac;
        tr.col[i * 3 + 1] = 0.36 - 0.17 * sFrac;
        tr.col[i * 3 + 2] = 0.28 - 0.15 * sFrac;
      }
      tr.geom.attributes.position.needsUpdate = true;
      tr.geom.attributes.color.needsUpdate = true;
      tr.geom.computeVertexNormals();
    }
  }

  function updateLinks(fi, alpha) {
    for (const lk of linkItems) {
      const nF = Math.floor(lk.endpoints.length / 6);
      if (nF === 0) continue;
      const f0 = Math.min(nF - 1, fi);
      const f1 = Math.min(nF - 1, fi + 1);
      const o0 = f0 * 6, o1 = f1 * 6;
      const ax = lk.endpoints[o0] + (lk.endpoints[o1] - lk.endpoints[o0]) * alpha;
      const ay = lk.endpoints[o0 + 1] + (lk.endpoints[o1 + 1] - lk.endpoints[o0 + 1]) * alpha;
      const az = lk.endpoints[o0 + 2] + (lk.endpoints[o1 + 2] - lk.endpoints[o0 + 2]) * alpha;
      const bx = lk.endpoints[o0 + 3] + (lk.endpoints[o1 + 3] - lk.endpoints[o0 + 3]) * alpha;
      const by = lk.endpoints[o0 + 4] + (lk.endpoints[o1 + 4] - lk.endpoints[o0 + 4]) * alpha;
      const bz = lk.endpoints[o0 + 5] + (lk.endpoints[o1 + 5] - lk.endpoints[o0 + 5]) * alpha;

      if (lk.style === 'rod') {
        orientCylinderBetween(lk.rod, ax, ay, az, bx, by, bz, lk.r);
      } else if (lk.style === 'actuator') {
        const mx = ax + (bx - ax) * 0.55;
        const my = ay + (by - ay) * 0.55;
        const mz = az + (bz - az) * 0.55;
        orientCylinderBetween(lk.outer, ax, ay, az, mx, my, mz, lk.r * 1.25);
        orientCylinderBetween(lk.inner, ax + (bx - ax) * 0.35, ay + (by - ay) * 0.35, az + (bz - az) * 0.35, bx, by, bz, lk.r * 0.72);
      } else if (lk.style === 'spring') {
        // Update 8-turn helix vertices and normals in-place (constant topology, zero dispose/alloc).
        _vA.set(ax, ay, az);
        _vB.set(bx, by, bz);
        _vDir.subVectors(_vB, _vA);
        const len = _vDir.length();
        if (len < 1e-6) continue;
        _vDir.divideScalar(len);
        const refX = Math.abs(_vDir.z) < 0.9 ? 0 : 1;
        const refY = 0;
        const refZ = Math.abs(_vDir.z) < 0.9 ? 1 : 0;
        // u = normalize(dir x ref)
        let ux = _vDir.y * refZ - _vDir.z * refY;
        let uy = _vDir.z * refX - _vDir.x * refZ;
        let uz = _vDir.x * refY - _vDir.y * refX;
        const ul = Math.hypot(ux, uy, uz) || 1;
        ux /= ul; uy /= ul; uz /= ul;
        // v = dir x u
        const vx = _vDir.y * uz - _vDir.z * uy;
        const vy = _vDir.z * ux - _vDir.x * uz;
        const vz = _vDir.x * uy - _vDir.y * ux;
        const meta = lk.springMeta;
        const turns = meta ? meta.turns : 8;
        const nSeg = meta ? meta.nSeg : turns * 10;
        const nRad = meta ? meta.nRad : 6;
        const coilR = meta ? meta.coilR : lk.r * 2.2;
        const wireR = meta ? meta.wireR : lk.r * 0.42;
        const posAttr = lk.mesh.geometry.getAttribute('position');
        const nrmAttr = lk.mesh.geometry.getAttribute('normal');
        if (!posAttr || !nrmAttr) continue;
        const posArr = posAttr.array;
        const nrmArr = nrmAttr.array;
        const dAng = (turns * Math.PI * 2) / nSeg;
        let ptr = 0;
        for (let i = 0; i <= nSeg; i++) {
          const t = i / nSeg;
          const ang = t * turns * Math.PI * 2;
          const ca = Math.cos(ang), sa = Math.sin(ang);
          const endTaper = Math.min(1, t * 12, (1 - t) * 12);
          const rr = coilR * endTaper;
          const cx = ax + _vDir.x * (t * len) + rr * (ca * ux + sa * vx);
          const cy = ay + _vDir.y * (t * len) + rr * (ca * uy + sa * vy);
          const cz = az + _vDir.z * (t * len) + rr * (ca * uz + sa * vz);
          // Radial outward vector from helix axis (normal1) and approximate binormal along axis.
          const r1x = ca * ux + sa * vx;
          const r1y = ca * uy + sa * vy;
          const r1z = ca * uz + sa * vz;
          // Tangent of helix: dir*(len/nSeg) + coilR*dAng*(-sa*u + ca*v)
          let tx = _vDir.x * (len / nSeg) + rr * dAng * (-sa * ux + ca * vx);
          let ty = _vDir.y * (len / nSeg) + rr * dAng * (-sa * uy + ca * vy);
          let tz = _vDir.z * (len / nSeg) + rr * dAng * (-sa * uz + ca * vz);
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx /= tl; ty /= tl; tz /= tl;
          // Binormal = normalize(t x r1)
          let bxv = ty * r1z - tz * r1y;
          let byv = tz * r1x - tx * r1z;
          let bzv = tx * r1y - ty * r1x;
          const bl = Math.hypot(bxv, byv, bzv) || 1;
          bxv /= bl; byv /= bl; bzv /= bl;
          for (let j = 0; j <= nRad; j++) {
            const th = (j / nRad) * Math.PI * 2;
            const ct = Math.cos(th), st = Math.sin(th);
            const nx = ct * r1x + st * bxv;
            const ny = ct * r1y + st * byv;
            const nz = ct * r1z + st * bzv;
            posArr[ptr] = cx + wireR * nx;
            posArr[ptr + 1] = cy + wireR * ny;
            posArr[ptr + 2] = cz + wireR * nz;
            nrmArr[ptr] = nx;
            nrmArr[ptr + 1] = ny;
            nrmArr[ptr + 2] = nz;
            ptr += 3;
          }
        }
        posAttr.needsUpdate = true;
        nrmAttr.needsUpdate = true;
        lk.mesh.geometry.computeBoundingSphere();
      }
    }
  }

  function updateGlyphs(fi) {
    const rtOn = !!(rtCtrl && rtCtrl.state.active);
    const tubeR = sceneSpan * 0.004;
    for (const gl of glyphItems) {
      const fr = gl.spec.frames[Math.min(gl.spec.frames.length - 1, fi)];
      if (!fr) continue;
      const segs = bin.read(fr.segs);
      const tones = bin.read(fr.tones);
      if (!segs || segs.length < 6) {
        gl.lineObj.visible = false;
        gl.tubeInst.visible = false;
        continue;
      }
      const nSegs = Math.floor(segs.length / 6);
      const col = new Float32Array(nSegs * 6);
      for (let s = 0; s < nSegs; s++) {
        const tone = tones ? tones[s] : 0;
        const rgb = GLYPH_TONE_RGB[tone] || GLYPH_TONE_RGB[0];
        const lr = srgbToLinear(rgb[0]), lg = srgbToLinear(rgb[1]), lb = srgbToLinear(rgb[2]);
        col[s * 6] = lr; col[s * 6 + 1] = lg; col[s * 6 + 2] = lb;
        col[s * 6 + 3] = lr; col[s * 6 + 4] = lg; col[s * 6 + 5] = lb;
      }
      gl.geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(segs), 3));
      gl.geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
      gl.lineObj.visible = !rtOn;

      if (rtOn && nSegs <= 4000) {
        if (gl.tubeInst.count < nSegs || !gl.tubeInst.instanceColor) {
          gl.grp.remove(gl.tubeInst);
          gl.tubeInst.dispose();
          gl.tubeInst = new THREE.InstancedMesh(unitCylGeom, gl.tubeMat, Math.max(1, nSegs));
          gl.tubeInst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(nSegs * 3), 3);
          gl.grp.add(gl.tubeInst);
        }
        gl.tubeInst.count = nSegs;
        for (let s = 0; s < nSegs; s++) {
          const o = s * 6;
          _vA.set(segs[o], segs[o + 1], segs[o + 2]);
          _vB.set(segs[o + 3], segs[o + 4], segs[o + 5]);
          _vDir.subVectors(_vB, _vA);
          const len = Math.max(1e-7, _vDir.length());
          _vDir.divideScalar(len);
          _vMid.addVectors(_vA, _vB).multiplyScalar(0.5);
          _qA.setFromUnitVectors(_yUp, _vDir);
          _vScl.set(tubeR, len, tubeR);
          _m4.compose(_vMid, _qA, _vScl);
          gl.tubeInst.setMatrixAt(s, _m4);
          const rgb = GLYPH_TONE_RGB[tones ? tones[s] : 0] || GLYPH_TONE_RGB[0];
          _col.setRGB(rgb[0], rgb[1], rgb[2]);
          gl.tubeInst.setColorAt(s, _col);
        }
        gl.tubeInst.instanceMatrix.needsUpdate = true;
        gl.tubeInst.instanceColor.needsUpdate = true;
        gl.tubeInst.visible = true;
      } else {
        gl.tubeInst.visible = false;
      }
    }
  }

  function updateParticles(fi) {
    for (const pt of particleItems) {
      const fr = pt.spec.frames[Math.min(pt.spec.frames.length - 1, fi)];
      if (!fr) {
        pt.inst.count = 0;
        continue;
      }
      const pos = bin.read(fr.pos);
      const vel = bin.read(fr.vel);
      if (!pos) {
        pt.inst.count = 0;
        continue;
      }
      const count = Math.min(pt.maxCount, Math.floor(pos.length / 3));
      pt.inst.count = count;
      let maxV = 1e-6;
      if (vel && vel.length >= count * 3) {
        for (let i = 0; i < count; i++) {
          const vm = Math.hypot(vel[i * 3], vel[i * 3 + 1], vel[i * 3 + 2]);
          if (vm > maxV) maxV = vm;
        }
      }
      _qA.identity();
      _vScl.set(pt.radius, pt.radius, pt.radius);
      for (let i = 0; i < count; i++) {
        _vMid.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        _m4.compose(_vMid, _qA, _vScl);
        pt.inst.setMatrixAt(i, _m4);
        if (vel && vel.length >= (i + 1) * 3) {
          const vm = Math.hypot(vel[i * 3], vel[i * 3 + 1], vel[i * 3 + 2]);
          evalColormapLinear(state.colormap, vm / maxV, _rgb);
          _col.setRGB(_rgb[0], _rgb[1], _rgb[2]);
        } else {
          _col.setRGB(pt.baseCol[0], pt.baseCol[1], pt.baseCol[2]);
        }
        pt.inst.setColorAt(i, _col);
      }
      pt.inst.instanceMatrix.needsUpdate = true;
      if (pt.inst.instanceColor) pt.inst.instanceColor.needsUpdate = true;
    }
  }

  function updateValvetrains(fi) {
    for (const vt of valvetrainItems) {
      const fr = vt.spec.frames[Math.min(vt.spec.frames.length - 1, fi)];
      if (!fr) continue;
      const pos = bin.read(fr.pos);
      const norm = bin.read(fr.norm);
      const col = bin.read(fr.col);
      const idx = bin.read(fr.idx);
      if (pos && pos.length >= 9) {
        vt.geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
        if (norm && norm.length === pos.length) {
          vt.geom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(norm), 3));
        }
        if (col) {
          const nV = Math.floor(pos.length / 3);
          const fCol = new Float32Array(nV * 3);
          const stride = col.length >= nV * 4 ? 4 : 3;
          const scale = col instanceof Uint8Array ? 1 / 255 : 1;
          for (let v = 0; v < nV; v++) {
            fCol[v * 3] = srgbToLinear(col[v * stride] * scale);
            fCol[v * 3 + 1] = srgbToLinear(col[v * stride + 1] * scale);
            fCol[v * 3 + 2] = srgbToLinear(col[v * stride + 2] * scale);
          }
          vt.geom.setAttribute('color', new THREE.BufferAttribute(fCol, 3));
        }
        if (idx) vt.geom.setIndex(new THREE.BufferAttribute(idx, 1));
        if (!norm) vt.geom.computeVertexNormals();
      }
      const lines = bin.read(fr.lines);
      if (lines && lines.length >= 6) {
        vt.lGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(lines), 3));
        vt.lObj.visible = true;
      } else {
        vt.lObj.visible = false;
      }
    }
  }

  function updateArrows(fi) {
    if (!arrowSys) return;
    const { spec, shafts, heads, maxArrows } = arrowSys;
    const meta = spec.meta || [];
    const nM = meta.length;
    const origins = bin.readFrame(spec.origins, fi, nM * 3);
    const vecsAll = bin.read(spec.vecs);
    const isSix = nM > 0 && vecsAll && vecsAll.length >= nM * 6 * Math.max(1, state.nFrames);
    const vecs = isSix
      ? bin.readFrame(spec.vecs, fi, nM * 6)
      : bin.readFrame(spec.vecs, fi, nM * 3);

    const drawList = [];
    let maxMag = 1e-9;

    const filterVec = (vx, vy, vz) => {
      if (state.arrowComp === 'x') return [vx, 0, 0, Math.abs(vx)];
      if (state.arrowComp === 'y') return [0, vy, 0, Math.abs(vy)];
      if (state.arrowComp === 'z') return [0, 0, vz, Math.abs(vz)];
      return [vx, vy, vz, Math.hypot(vx, vy, vz)];
    };

    if (origins && vecs && nM > 0) {
      if (isSix) {
        for (let i = 0; i < nM; i++) {
          if (state.showForces) {
            const [dx, dy, dz, mag] = filterVec(vecs[i * 6], vecs[i * 6 + 1], vecs[i * 6 + 2]);
            if (mag >= 1e-12) {
              if (mag > maxMag) maxMag = mag;
              drawList.push({
                ox: origins[i * 3], oy: origins[i * 3 + 1], oz: origins[i * 3 + 2],
                dx, dy, dz, mag, isMoment: false, rgb: [0.95, 0.45, 0.16],
              });
            }
          }
          if (state.showMoments) {
            const [dx, dy, dz, mag] = filterVec(vecs[i * 6 + 3], vecs[i * 6 + 4], vecs[i * 6 + 5]);
            if (mag >= 1e-12) {
              if (mag > maxMag) maxMag = mag;
              drawList.push({
                ox: origins[i * 3], oy: origins[i * 3 + 1], oz: origins[i * 3 + 2],
                dx, dy, dz, mag, isMoment: true, rgb: [0.68, 0.35, 0.96],
              });
            }
          }
        }
      } else {
        for (let i = 0; i < nM; i++) {
          const isMoment = meta[i].kind === 'moment';
          if (isMoment && !state.showMoments) continue;
          if (!isMoment && !state.showForces) continue;
          const [dx, dy, dz, mag] = filterVec(vecs[i * 3], vecs[i * 3 + 1], vecs[i * 3 + 2]);
          if (mag < 1e-12) continue;
          if (mag > maxMag) maxMag = mag;
          drawList.push({
            ox: origins[i * 3], oy: origins[i * 3 + 1], oz: origins[i * 3 + 2],
            dx, dy, dz, mag,
            isMoment,
            rgb: isMoment ? [0.68, 0.35, 0.96] : [0.95, 0.28, 0.28],
          });
        }
      }
    }

    if (state.showContacts && spec.contacts && spec.contacts.length) {
      const cFrame = spec.contacts[Math.min(spec.contacts.length - 1, fi)];
      const cPos = cFrame ? bin.read(cFrame.pos) : null;
      const cFor = cFrame ? bin.read(cFrame.force) : null;
      if (cPos && cFor) {
        const nc = Math.min(256, Math.floor(cPos.length / 3));
        for (let i = 0; i < nc; i++) {
          const [dx, dy, dz, mag] = filterVec(cFor[i * 3], cFor[i * 3 + 1], cFor[i * 3 + 2]);
          if (mag < 1e-12) continue;
          if (mag > maxMag) maxMag = mag;
          drawList.push({
            ox: cPos[i * 3], oy: cPos[i * 3 + 1], oz: cPos[i * 3 + 2],
            dx, dy, dz, mag,
            isMoment: false,
            rgb: [0.16, 0.82, 0.56],
          });
        }
      }
    }

    let sCnt = 0;
    let hCnt = 0;
    const baseLen = sceneSpan * 0.24 * state.arrowScale;
    for (let i = 0; i < drawList.length && sCnt < maxArrows; i++) {
      const a = drawList[i];
      const len = baseLen * (a.mag / maxMag);
      if (len < sceneSpan * 0.004) continue;
      if (!composeArrowMatrix(a.ox, a.oy, a.oz, a.dx, a.dy, a.dz, len, 0.9)) continue;
      _col.setRGB(a.rgb[0], a.rgb[1], a.rgb[2]);
      shafts.setMatrixAt(sCnt, _m4);
      shafts.setColorAt(sCnt, _col);
      sCnt++;
      heads.setMatrixAt(hCnt, _m4);
      heads.setColorAt(hCnt, _col);
      hCnt++;
      if (a.isMoment && hCnt < maxArrows * 2) {
        // Second stacked cone for moment vector
        const invM = 1 / a.mag;
        composeArrowMatrix(
          a.ox - a.dx * invM * len * 0.16,
          a.oy - a.dy * invM * len * 0.16,
          a.oz - a.dz * invM * len * 0.16,
          a.dx, a.dy, a.dz, len, 0.9
        );
        heads.setMatrixAt(hCnt, _m4);
        heads.setColorAt(hCnt, _col);
        hCnt++;
      }
    }
    shafts.count = sCnt;
    heads.count = hCnt;
    shafts.instanceMatrix.needsUpdate = true;
    heads.instanceMatrix.needsUpdate = true;
    if (shafts.instanceColor) shafts.instanceColor.needsUpdate = true;
    if (heads.instanceColor) heads.instanceColor.needsUpdate = true;
  }

  function cfdFieldMeta(fieldKey) {
    const map = {
      speed: ['Speed |u|', 'm/s', false],
      ux: ['Velocity u_x', 'm/s', true],
      uy: ['Velocity u_y', 'm/s', true],
      uz: ['Velocity u_z', 'm/s', true],
      p: ['Gauge Pressure', 'Pa', true],
      vort: ['Vorticity |ω|', '1/s', false],
      q: ['Q-Criterion', '1/s²', true],
      temp: ['Temperature', 'K', false],
    };
    if (map[fieldKey]) return map[fieldKey];
    if (fieldKey.startsWith('extra:')) {
      const nm = fieldKey.slice(6);
      const ex = cfdExtrasCatalogue.find((e) => e.name === nm);
      if (ex) return [ex.name, ex.unit || '', !!ex.signed];
    }
    return ['Speed |u|', 'm/s', false];
  }

  function extractCfdScalarArray(item, fi, block, fieldKey, isVol) {
    if (!block) return null;
    const ux = bin.read(block.ux || block.ua);
    const uy = bin.read(block.uy || block.ub);
    const uz = bin.read(block.uz || block.un);
    const n = ux ? ux.length : 0;
    if (fieldKey === 'ux') return ux;
    if (fieldKey === 'uy') return uy;
    if (fieldKey === 'uz') return uz;
    if (fieldKey === 'p') return bin.read(block.p || block.pressure);
    if (fieldKey === 'temp') return bin.read(block.temp || block.temperature || block.t);
    if (fieldKey === 'phi') return bin.read(block.phi || block.alpha);
    if (fieldKey.startsWith('extra:')) {
      const nm = fieldKey.slice(6);
      const ei = (item.spec.extras || []).findIndex((e) => e.name === nm);
      const exList = block.extras || block.extra;
      if (ei >= 0 && exList && exList[ei]) return bin.read(exList[ei]);
      return null;
    }
    if (fieldKey === 'vort' || fieldKey === 'q') {
      const direct = bin.read(fieldKey === 'vort' ? block.vort || block.vorticity : block.q || block.qCriterion);
      if (direct) return direct;
      if (isVol && ux && uy) {
        let cached = item.derivedCache.get(fi);
        if (!cached) {
          cached = computeVorticityAndQ(ux, uy, uz, block.nx, block.ny, block.nz, block.size || item.spec.size || [1, 1, 1]);
          item.derivedCache.set(fi, cached);
        }
        return fieldKey === 'vort' ? cached.vort : cached.qcrit;
      }
      return null;
    }
    // Speed |u|
    if (ux && uy) {
      const spd = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const a = ux[i], b = uy[i], c = uz ? uz[i] : 0;
        spd[i] = Math.hypot(a, b, c);
      }
      return spd;
    }
    return bin.read(block.speed);
  }

  function updateCfd(fi, colorbarsOut) {
    if (!cfdItems.length) return;
    const [fLabel, fUnit, fSigned] = cfdFieldMeta(state.cfdField);
    const cmap = fSigned && state.colormap === 'default' ? 'diverging' : state.colormap;
    let gMin = Infinity, gMax = -Infinity;

    for (const item of cfdItems) {
      item.boxGrp.visible = state.cfdShowBox;
      const fr = item.spec.frames && item.spec.frames[Math.min(item.spec.frames.length - 1, fi)];
      if (!fr) continue;
      const domLo = fr.lo || item.spec.lo || [0, 0, 0];
      const domSz = fr.size || item.spec.size || [1, 1, 1];

      // 1. 2D output plane
      const pl = fr.plane;
      if (pl && state.cfdShowPlane) {
        const vals = extractCfdScalarArray(item, fi, pl, state.cfdField, false);
        const solid = bin.read(pl.solid);
        const nu = pl.nu || pl.nx || 2;
        const nv = pl.nv || pl.ny || 2;
        if (vals && vals.length >= nu * nv) {
          const [lo, hi] = computeMinMax(vals, fSigned);
          gMin = Math.min(gMin, lo); gMax = Math.max(gMax, hi);
          const inv = 1 / Math.max(1e-12, hi - lo);
          const pos = new Float32Array(nu * nv * 3);
          const col = new Float32Array(nu * nv * 3);
          const pAxis = item.spec.planeAxis !== undefined ? item.spec.planeAxis : 2;
          const pAt = item.spec.planeAt !== undefined ? item.spec.planeAt : domLo[pAxis] + domSz[pAxis] * 0.5;
          const axU = pAxis === 0 ? 1 : 0;
          const axV = pAxis === 2 ? 1 : 2;

          for (let j = 0; j < nv; j++) {
            for (let i = 0; i < nu; i++) {
              const k = j * nu + i;
              const u = domLo[axU] + (i / Math.max(1, nu - 1)) * domSz[axU];
              const v = domLo[axV] + (j / Math.max(1, nv - 1)) * domSz[axV];
              const pt = [0, 0, 0];
              pt[pAxis] = pAt; pt[axU] = u; pt[axV] = v;
              pos[k * 3] = pt[0]; pos[k * 3 + 1] = pt[1]; pos[k * 3 + 2] = pt[2];
              evalColormapLinear(cmap, (vals[k] - lo) * inv, _rgb);
              col[k * 3] = _rgb[0]; col[k * 3 + 1] = _rgb[1]; col[k * 3 + 2] = _rgb[2];
            }
          }
          const idx = [];
          for (let j = 0; j < nv - 1; j++) {
            for (let i = 0; i < nu - 1; i++) {
              const a = j * nu + i, b = a + 1, c = a + nu, d = c + 1;
              if (solid && (solid[a] > 0 || solid[b] > 0 || solid[c] > 0 || solid[d] > 0)) continue;
              idx.push(a, b, d, a, d, c);
            }
          }
          const g = item.planeMesh.geometry;
          g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
          g.setAttribute('color', new THREE.BufferAttribute(col, 3));
          g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
          g.computeVertexNormals();
          item.planeMat.opacity = state.cfdSliceAlpha;
          item.planeMesh.visible = idx.length > 0;
        } else {
          item.planeMesh.visible = false;
        }
      } else {
        item.planeMesh.visible = false;
      }

      // 2. 3D Volume (Interactive X/Y/Z Slice + Isosurface + Vectors + Streamlines)
      const vol = fr.vol;
      if (vol && vol.nx && vol.ny && vol.nz) {
        const { nx, ny, nz } = vol;
        const solid = bin.read(vol.solid);
        const vals = extractCfdScalarArray(item, fi, vol, state.cfdField, true);
        const [lo, hi] = vals ? computeMinMax(vals, fSigned) : [0, 1];
        if (vals) {
          gMin = Math.min(gMin, lo); gMax = Math.max(gMax, hi);
        }
        const inv = 1 / Math.max(1e-12, hi - lo);

        // Volume cut slice
        if (state.cfdShowSlice && vals) {
          const ax = state.cfdSliceAxis;
          const axU = ax === 0 ? 1 : 0;
          const axV = ax === 2 ? 1 : 2;
          const dims = [nx, ny, nz];
          const nu = dims[axU], nv = dims[axV];
          const fSlice = state.cfdSliceFrac * (dims[ax] - 1);
          const coordW = domLo[ax] + state.cfdSliceFrac * domSz[ax];
          const pos = new Float32Array(nu * nv * 3);
          const col = new Float32Array(nu * nv * 3);
          const masked = new Uint8Array(nu * nv);

          for (let j = 0; j < nv; j++) {
            for (let i = 0; i < nu; i++) {
              const fc = [0, 0, 0];
              fc[ax] = fSlice; fc[axU] = i; fc[axV] = j;
              const v = sampleVolTrilinear(vals, nx, ny, nz, fc[0], fc[1], fc[2]);
              const k = j * nu + i;
              if (solid) {
                const si = (Math.round(fc[2]) * ny + Math.round(fc[1])) * nx + Math.round(fc[0]);
                masked[k] = solid[si] > 0 ? 1 : 0;
              }
              const wp = [0, 0, 0];
              wp[ax] = coordW;
              wp[axU] = domLo[axU] + (i / Math.max(1, nu - 1)) * domSz[axU];
              wp[axV] = domLo[axV] + (j / Math.max(1, nv - 1)) * domSz[axV];
              pos[k * 3] = wp[0]; pos[k * 3 + 1] = wp[1]; pos[k * 3 + 2] = wp[2];
              evalColormapLinear(cmap, (v - lo) * inv, _rgb);
              col[k * 3] = _rgb[0]; col[k * 3 + 1] = _rgb[1]; col[k * 3 + 2] = _rgb[2];
            }
          }
          const idx = [];
          for (let j = 0; j < nv - 1; j++) {
            for (let i = 0; i < nu - 1; i++) {
              const a = j * nu + i, b = a + 1, c = a + nu, d = c + 1;
              if (masked[a] || masked[b] || masked[c] || masked[d]) continue;
              idx.push(a, b, d, a, d, c);
            }
          }
          const g = item.sliceMesh.geometry;
          g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
          g.setAttribute('color', new THREE.BufferAttribute(col, 3));
          g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
          g.computeVertexNormals();
          item.sliceMat.opacity = state.cfdSliceAlpha;
          item.sliceMesh.visible = idx.length > 0;
        } else {
          item.sliceMesh.visible = false;
        }

        // Marching-tetrahedra Isosurface
        if (state.cfdShowIso) {
          const phiArr = item.spec.freeSurface ? extractCfdScalarArray(item, fi, vol, 'phi', true) : null;
          const isoSrc = phiArr || vals;
          const colSrc = extractCfdScalarArray(item, fi, vol, state.cfdIsoColorField, true) || vals || isoSrc;
          if (isoSrc) {
            const [iLo, iHi] = phiArr ? [0, 1] : computeMinMax(isoSrc, fSigned);
            const isoVal = iLo + state.cfdIsoFrac * (iHi - iLo);
            const isoRes = buildVolumeIsosurface(nx, ny, nz, domLo, domSz, isoSrc, colSrc, solid, isoVal);
            if (isoRes.pos.length >= 9) {
              const [cLo, cHi] = computeMinMax(isoRes.col, false);
              const cInv = 1 / Math.max(1e-12, cHi - cLo);
              const vCol = new Float32Array(isoRes.col.length * 3);
              for (let k = 0; k < isoRes.col.length; k++) {
                evalColormapLinear(cmap, (isoRes.col[k] - cLo) * cInv, _rgb);
                vCol[k * 3] = _rgb[0]; vCol[k * 3 + 1] = _rgb[1]; vCol[k * 3 + 2] = _rgb[2];
              }
              const g = item.isoMesh.geometry;
              g.setAttribute('position', new THREE.BufferAttribute(isoRes.pos, 3));
              g.setAttribute('color', new THREE.BufferAttribute(vCol, 3));
              g.setIndex(null);
              g.computeVertexNormals();
              item.isoMat.opacity = state.cfdIsoAlpha;
              item.isoMesh.visible = true;
            } else {
              item.isoMesh.visible = false;
            }
          }
        } else {
          item.isoMesh.visible = false;
        }

        // 3D Velocity Vectors
        const ux = bin.read(vol.ux), uy = bin.read(vol.uy), uz = bin.read(vol.uz);
        if (state.cfdShowVectors && ux && uy) {
          const stride = Math.max(1, Math.round(Math.cbrt((nx * ny * nz) / 500)));
          let maxV = 1e-6;
          for (let i = 0; i < ux.length; i += stride) {
            const m = Math.hypot(ux[i], uy[i], uz ? uz[i] : 0);
            if (m > maxV) maxV = m;
          }
          const cellStep = Math.max(domSz[0] / nx, domSz[1] / ny, domSz[2] / nz) * stride * 1.4;
          let cnt = 0;
          for (let k = 0; k < nz && cnt < item.maxVecs; k += stride) {
            for (let j = 0; j < ny && cnt < item.maxVecs; j += stride) {
              for (let i = 0; i < nx && cnt < item.maxVecs; i += stride) {
                const id = (k * ny + j) * nx + i;
                if (solid && solid[id] > 0) continue;
                const vx = ux[id], vy = uy[id], vz = uz ? uz[id] : 0;
                const mag = Math.hypot(vx, vy, vz);
                if (mag < maxV * 0.03) continue;
                const ox = domLo[0] + (i / Math.max(1, nx - 1)) * domSz[0];
                const oy = domLo[1] + (j / Math.max(1, ny - 1)) * domSz[1];
                const oz = domLo[2] + (k / Math.max(1, nz - 1)) * domSz[2];
                if (!composeArrowMatrix(ox, oy, oz, vx, vy, vz, cellStep * (0.3 + 0.7 * (mag / maxV)), 0.85)) continue;
                evalColormapLinear(cmap, mag / maxV, _rgb);
                _col.setRGB(_rgb[0], _rgb[1], _rgb[2]);
                item.vecShafts.setMatrixAt(cnt, _m4);
                item.vecShafts.setColorAt(cnt, _col);
                item.vecHeads.setMatrixAt(cnt, _m4);
                item.vecHeads.setColorAt(cnt, _col);
                cnt++;
              }
            }
          }
          item.vecShafts.count = cnt;
          item.vecHeads.count = cnt;
          item.vecShafts.instanceMatrix.needsUpdate = true;
          item.vecHeads.instanceMatrix.needsUpdate = true;
          item.vecShafts.instanceColor.needsUpdate = true;
          item.vecHeads.instanceColor.needsUpdate = true;
        } else {
          item.vecShafts.count = 0;
          item.vecHeads.count = 0;
        }

        // 3D RK2 Streamlines (TubeGeometry so ray-traceable in MuTracer)
        while (item.streamGrp.children.length) {
          const ch = item.streamGrp.children.pop();
          if (ch.geometry) ch.geometry.dispose();
          if (ch.material) ch.material.dispose();
        }
        if (state.cfdShowStreamlines && ux && uy) {
          const traces = traceCfdStreamlines(ux, uy, uz, solid, nx, ny, nz, domLo, domSz, 24);
          let maxS = 1e-6;
          for (const ln of traces) for (const p of ln) if (p[3] > maxS) maxS = p[3];
          const tubeR = Math.max(domSz[0], domSz[1], domSz[2]) * 0.0045;
          for (const ln of traces) {
            const pts = ln.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
            const curve = new THREE.CatmullRomCurve3(pts);
            const tGeom = new THREE.TubeGeometry(curve, Math.min(64, ln.length * 2), tubeR, 5, false);
            const avgS = ln.reduce((acc, p) => acc + p[3], 0) / ln.length;
            evalColormapLinear(cmap, avgS / maxS, _rgb);
            const tMat = new THREE.MeshStandardMaterial({
              color: new THREE.Color(_rgb[0], _rgb[1], _rgb[2]),
              roughness: 0.35,
            });
            item.streamGrp.add(new THREE.Mesh(tGeom, tMat));
          }
        }
      }

      // 3. CFD Lagrangian particles
      if (state.cfdShowParticles && fr.particles) {
        const sets = Array.isArray(fr.particles) ? fr.particles : [fr.particles];
        const r = Math.max(domSz[0], domSz[1], domSz[2]) * 0.007;
        _qA.identity();
        _vScl.set(r, r, r);
        _col.setHex(0x38bdf8);
        let cnt = 0;
        for (const ps of sets) {
          const lPts = bin.read(ps.pos || ps);
          if (!lPts || lPts.length < 3) continue;
          const nSet = Math.floor(lPts.length / 3);
          for (let i = 0; i < nSet && cnt < item.maxCfdPts; i++) {
            _vMid.set(lPts[i * 3], lPts[i * 3 + 1], lPts[i * 3 + 2]);
            _m4.compose(_vMid, _qA, _vScl);
            item.ptInst.setMatrixAt(cnt, _m4);
            item.ptInst.setColorAt(cnt, _col);
            cnt++;
          }
        }
        item.ptInst.count = cnt;
        item.ptInst.instanceMatrix.needsUpdate = true;
        item.ptInst.instanceColor.needsUpdate = true;
      } else {
        item.ptInst.count = 0;
      }
    }

    if (Number.isFinite(gMin) && Number.isFinite(gMax)) {
      colorbarsOut.push({ label: fLabel, unit: fUnit, min: gMin, max: gMax, cmap });
    }
  }

  function mag3dFieldMeta(key) {
    const m = {
      bMag: ['|B|', 'T', false],
      bx: ['B_x', 'T', true],
      by: ['B_y', 'T', true],
      bz: ['B_z', 'T', true],
      hMag: ['|H|', 'A/m', false],
      hx: ['H_x', 'A/m', true],
      hy: ['H_y', 'A/m', true],
      hz: ['H_z', 'A/m', true],
      jMag: ['|J|', 'A/m²', false],
      loss: ['Loss Density', 'W/m³', false],
      energy: ['Energy Density', 'J/m³', false],
      phi: ['Magnetic Potential φ', 'A', true],
    };
    return m[key] || m.bMag;
  }

  function updateMag3d(fi, colorbarsOut) {
    if (!mag3dItems.length) return;
    const [fLabel, fUnit, fSigned] = mag3dFieldMeta(state.mag3dField);
    const cmap = fSigned && state.colormap === 'default' ? 'diverging' : state.colormap;
    let gMin = Infinity, gMax = -Infinity;

    for (const item of mag3dItems) {
      const fr = item.spec.frames && item.spec.frames[Math.min(item.spec.frames.length - 1, fi)];
      if (!fr || !state.mag3dField) {
        // Geometry-only fallback when all scalar fields are omitted
        if (state.mag3dShowSurf && item.surfTris) {
          const nST = Math.floor(item.surfTris.length / 3);
          const sPos = [];
          const sCol = [];
          const lr = srgbToLinear(0.58), lg = srgbToLinear(0.64), lb = srgbToLinear(0.74);
          for (let t = 0; t < nST; t++) {
            if (state.mag3dSkipAir && item.surfIsAir && item.surfIsAir[t]) continue;
            for (let k = 0; k < 3; k++) {
              const vi = item.surfTris[t * 3 + k] * 3;
              sPos.push(item.verts[vi], item.verts[vi + 1], item.verts[vi + 2]);
              sCol.push(lr, lg, lb);
            }
          }
          const g = item.surfMesh.geometry;
          g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(sPos), 3));
          g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(sCol), 3));
          g.setIndex(null);
          g.computeVertexNormals();
          item.surfMesh.visible = sPos.length >= 9;
        } else {
          item.surfMesh.visible = false;
        }
        item.sliceMesh.visible = false;
        item.isoMesh.visible = false;
        item.vecShafts.count = 0;
        item.vecHeads.count = 0;
        continue;
      }

      const cph = Math.cos(state.phase), sph = Math.sin(state.phase);
      const getHarmonic = (reKey, imKey) => {
        const re = bin.read(fr[reKey]);
        const im = state.mag3dHarmonicAnim ? bin.read(fr[imKey]) : null;
        if (!re) return null;
        if (!im) return re;
        const out = new Float32Array(re.length);
        for (let i = 0; i < re.length; i++) out[i] = re[i] * cph - im[i] * sph;
        return out;
      };

      let scal = null;
      if (state.mag3dField === 'bx') scal = getHarmonic('bx', 'bxIm');
      else if (state.mag3dField === 'by') scal = getHarmonic('by', 'byIm');
      else if (state.mag3dField === 'bz') scal = getHarmonic('bz', 'bzIm');
      else scal = bin.read(fr[state.mag3dField]);
      if (!scal) scal = bin.read(fr.bMag);
      if (!scal) continue;

      const [lo, hi] = computeMinMax(scal, fSigned);
      gMin = Math.min(gMin, lo); gMax = Math.max(gMax, hi);
      const inv = 1 / Math.max(1e-12, hi - lo);

      // Surface heatmap
      if (state.mag3dShowSurf && item.surfTris && item.surfTet) {
        const nST = Math.floor(item.surfTris.length / 3);
        const sPos = [];
        const sCol = [];
        for (let t = 0; t < nST; t++) {
          if (state.mag3dSkipAir && item.surfIsAir && item.surfIsAir[t]) continue;
          const tetId = item.surfTet[t];
          evalColormapLinear(cmap, (scal[tetId] - lo) * inv, _rgb);
          for (let k = 0; k < 3; k++) {
            const vi = item.surfTris[t * 3 + k] * 3;
            sPos.push(item.verts[vi], item.verts[vi + 1], item.verts[vi + 2]);
            sCol.push(_rgb[0], _rgb[1], _rgb[2]);
          }
        }
        const g = item.surfMesh.geometry;
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(sPos), 3));
        g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(sCol), 3));
        g.setIndex(null);
        g.computeVertexNormals();
        item.surfMesh.visible = sPos.length >= 9;
      } else {
        item.surfMesh.visible = false;
      }

      // Interactive tet-plane slice
      if (state.mag3dShowSlice && item.tets) {
        const ax = state.mag3dSliceAxis;
        const coord = item.bMin[ax] + state.mag3dSliceFrac * (item.bMax[ax] - item.bMin[ax]);
        const sl = buildTetPlaneSlice(item.verts, item.tets, scal, ax, coord, null);
        if (sl.pos.length >= 9) {
          const sCol = new Float32Array(sl.val.length * 3);
          for (let k = 0; k < sl.val.length; k++) {
            evalColormapLinear(cmap, (sl.val[k] - lo) * inv, _rgb);
            sCol[k * 3] = _rgb[0]; sCol[k * 3 + 1] = _rgb[1]; sCol[k * 3 + 2] = _rgb[2];
          }
          const g = item.sliceMesh.geometry;
          g.setAttribute('position', new THREE.BufferAttribute(sl.pos, 3));
          g.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
          g.setIndex(null);
          g.computeVertexNormals();
          item.sliceMat.opacity = state.mag3dSliceAlpha;
          item.sliceMesh.visible = true;
        } else {
          item.sliceMesh.visible = false;
        }
      } else {
        item.sliceMesh.visible = false;
      }

      // Marching-tetrahedra |B| Isosurface
      const bMag = bin.read(fr.bMag) || scal;
      if (state.mag3dShowIso && item.tets && bMag) {
        const [bLo, bHi] = computeMinMax(bMag, false);
        const isoVal = bLo + state.mag3dIsoFrac * (bHi - bLo);
        const iso = buildTetIsosurface(item.verts, item.tets, bMag, isoVal, null);
        if (iso.pos.length >= 9) {
          const iCol = new Float32Array(iso.val.length * 3);
          evalColormapLinear(cmap, state.mag3dIsoFrac, _rgb);
          for (let k = 0; k < iso.val.length; k++) {
            iCol[k * 3] = _rgb[0]; iCol[k * 3 + 1] = _rgb[1]; iCol[k * 3 + 2] = _rgb[2];
          }
          const g = item.isoMesh.geometry;
          g.setAttribute('position', new THREE.BufferAttribute(iso.pos, 3));
          g.setAttribute('color', new THREE.BufferAttribute(iCol, 3));
          g.setIndex(null);
          g.computeVertexNormals();
          item.isoMat.opacity = state.mag3dIsoAlpha;
          item.isoMesh.visible = true;
        } else {
          item.isoMesh.visible = false;
        }
      } else {
        item.isoMesh.visible = false;
      }

      // B / H vector arrows
      const vxArr = state.mag3dVectorH ? bin.read(fr.hx) : getHarmonic('bx', 'bxIm');
      const vyArr = state.mag3dVectorH ? bin.read(fr.hy) : getHarmonic('by', 'byIm');
      const vzArr = state.mag3dVectorH ? bin.read(fr.hz) : getHarmonic('bz', 'bzIm');
      if (state.mag3dShowVectors && item.tets && vxArr && vyArr && vzArr) {
        const nT = Math.floor(item.tets.length / 4);
        const stride = Math.max(1, Math.floor(nT / item.maxVecs));
        let maxV = 1e-12;
        for (let t = 0; t < nT; t += stride) {
          const m = Math.hypot(vxArr[t], vyArr[t], vzArr[t]);
          if (m > maxV) maxV = m;
        }
        const aLen = sceneSpan * 0.075;
        let cnt = 0;
        for (let t = 0; t < nT && cnt < item.maxVecs; t += stride) {
          const vx = vxArr[t], vy = vyArr[t], vz = vzArr[t];
          const m = Math.hypot(vx, vy, vz);
          if (m < maxV * 0.04) continue;
          const b = t * 4;
          let cx = 0, cy = 0, cz = 0;
          for (let k = 0; k < 4; k++) {
            const vi = item.tets[b + k] * 3;
            cx += item.verts[vi]; cy += item.verts[vi + 1]; cz += item.verts[vi + 2];
          }
          if (!composeArrowMatrix(cx * 0.25, cy * 0.25, cz * 0.25, vx, vy, vz, aLen * (0.35 + 0.65 * (m / maxV)), 0.85)) continue;
          evalColormapLinear(cmap, m / maxV, _rgb);
          _col.setRGB(_rgb[0], _rgb[1], _rgb[2]);
          item.vecShafts.setMatrixAt(cnt, _m4);
          item.vecShafts.setColorAt(cnt, _col);
          item.vecHeads.setMatrixAt(cnt, _m4);
          item.vecHeads.setColorAt(cnt, _col);
          cnt++;
        }
        item.vecShafts.count = cnt;
        item.vecHeads.count = cnt;
        item.vecShafts.instanceMatrix.needsUpdate = true;
        item.vecHeads.instanceMatrix.needsUpdate = true;
        item.vecShafts.instanceColor.needsUpdate = true;
        item.vecHeads.instanceColor.needsUpdate = true;
      } else {
        item.vecShafts.count = 0;
        item.vecHeads.count = 0;
      }

      // 3D RK4 B-field Streamlines
      while (item.streamGrp.children.length) {
        const ch = item.streamGrp.children.pop();
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) ch.material.dispose();
      }
      if (state.mag3dShowStreamlines && item.tets && vxArr && vyArr && vzArr) {
        const traces = traceMag3dStreamlines(
          item.verts, item.tets, vxArr, vyArr, vzArr, item.elemRegion, item.spec.airRegion, 26
        );
        let maxB = 1e-12;
        for (const ln of traces) for (const p of ln) if (p[3] > maxB) maxB = p[3];
        const tubeR = sceneSpan * 0.004;
        for (const ln of traces) {
          const pts = ln.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
          const curve = new THREE.CatmullRomCurve3(pts);
          const avgB = ln.reduce((acc, p) => acc + p[3], 0) / ln.length;
          evalColormapLinear(cmap, avgB / maxB, _rgb);
          item.streamGrp.add(
            new THREE.Mesh(
              new THREE.TubeGeometry(curve, Math.min(48, ln.length * 2), tubeR, 5, false),
              new THREE.MeshStandardMaterial({ color: new THREE.Color(_rgb[0], _rgb[1], _rgb[2]), roughness: 0.35 })
            )
          );
        }
      }
    }

    if (Number.isFinite(gMin) && Number.isFinite(gMax)) {
      colorbarsOut.push({ label: fLabel, unit: fUnit, min: gMin, max: gMax, cmap });
    }
  }

  function mag2dFieldMeta(key, axi) {
    const m = {
      bMag: ['|B|', 'T', false],
      bx: [axi ? 'B_r' : 'B_x', 'T', true],
      by: [axi ? 'B_z' : 'B_y', 'T', true],
      hMag: ['|H|', 'A/m', false],
      hx: [axi ? 'H_r' : 'H_x', 'A/m', true],
      hy: [axi ? 'H_z' : 'H_y', 'A/m', true],
      az: [axi ? 'Flux r·A_φ' : 'Vector Potential A_z', axi ? 'Wb/(2π)' : 'Wb/m', true],
      jMag: [axi ? '|J_φ|' : '|J_z|', 'A/m²', false],
      loss: ['Loss Density', 'W/m³', false],
      energy: ['Energy Density', 'J/m³', false],
    };
    return m[key] || m.bMag;
  }

  function updateMag2d(fi, colorbarsOut) {
    if (!mag2dItems.length) return;
    const isAxi = mag2dItems[0].spec.axisymmetric;
    const [fLabel, fUnit, fSigned] = mag2dFieldMeta(state.mag2dField, isAxi);
    const cmap = fSigned && state.colormap === 'default' ? 'diverging' : state.colormap;
    let gMin = Infinity, gMax = -Infinity;

    for (const item of mag2dItems) {
      const fr = item.spec.frames && item.spec.frames[Math.min(item.spec.frames.length - 1, fi)];
      if (!fr || !state.mag2dField) {
        item.fieldMesh.visible = false;
        item.contourObj.visible = false;
        item.vecShafts.count = 0;
        item.vecHeads.count = 0;
        continue;
      }
      item.fieldMesh.visible = true;

      // Sliding-band motion if present
      if (fr.rotorAngle) {
        const axV = new THREE.Vector3(...item.axAxis).normalize();
        item.motionGrp.quaternion.setFromAxisAngle(axV, fr.rotorAngle);
      } else {
        item.motionGrp.quaternion.identity();
      }
      if (fr.translation) {
        item.motionGrp.position.set(
          item.uAxis[0] * fr.translation,
          item.uAxis[1] * fr.translation,
          item.uAxis[2] * fr.translation
        );
      } else {
        item.motionGrp.position.set(0, 0, 0);
      }

      const cph = Math.cos(state.phase), sph = Math.sin(state.phase);
      const getHarm = (kRe, kIm) => {
        const re = bin.read(fr[kRe]);
        const im = state.mag2dHarmonicAnim ? bin.read(fr[kIm]) : null;
        if (!re) return null;
        if (!im) return re;
        const out = new Float32Array(re.length);
        for (let i = 0; i < re.length; i++) out[i] = re[i] * cph - im[i] * sph;
        return out;
      };

      let scal = null;
      if (state.mag2dField === 'bx') scal = getHarm('bx', 'bxIm');
      else if (state.mag2dField === 'by') scal = getHarm('by', 'byIm');
      else if (state.mag2dField === 'hx') scal = getHarm('hx', 'hxIm');
      else if (state.mag2dField === 'hy') scal = getHarm('hy', 'hyIm');
      else if (state.mag2dField === 'az') scal = getHarm('az', 'azIm');
      else scal = bin.read(fr[state.mag2dField]);
      if (!scal) scal = bin.read(fr.bMag);
      if (!scal) continue;

      const [lo, hi] = computeMinMax(scal, fSigned);
      gMin = Math.min(gMin, lo); gMax = Math.max(gMax, hi);
      const inv = 1 / Math.max(1e-12, hi - lo);

      const nNodes = Math.floor(item.nodes.length / 2);
      const nTris = Math.floor(item.tris.length / 3);
      const isPerNode = scal.length === nNodes;
      const pos = new Float32Array(nTris * 9);
      const col = new Float32Array(nTris * 9);

      for (let t = 0; t < nTris; t++) {
        for (let k = 0; k < 3; k++) {
          const ni = item.tris[t * 3 + k];
          const wp = item.toWorld(item.nodes[ni * 2], item.nodes[ni * 2 + 1]);
          const o = (t * 3 + k) * 3;
          pos[o] = wp[0]; pos[o + 1] = wp[1]; pos[o + 2] = wp[2];
          const val = isPerNode ? scal[ni] : scal[t];
          evalColormapLinear(cmap, (val - lo) * inv, _rgb);
          col[o] = _rgb[0]; col[o + 1] = _rgb[1]; col[o + 2] = _rgb[2];
        }
      }
      const g = item.fieldMesh.geometry;
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.setIndex(null);
      g.computeVertexNormals();

      // Iso-flux Az contours
      const az = getHarm('az', 'azIm');
      if (state.mag2dShowContours && az && az.length === nNodes) {
        const [aLo, aHi] = computeMinMax(az, false);
        const levels = [];
        for (let k = 1; k <= 14; k++) levels.push(aLo + (k / 15) * (aHi - aLo));
        const segs = buildTriIsoContours(item.nodes, item.tris, az, levels, item.toWorld);
        item.contourObj.geometry.setAttribute('position', new THREE.BufferAttribute(segs, 3));
        item.contourObj.visible = segs.length >= 6;
      } else {
        item.contourObj.visible = false;
      }

      // 2D B / H Vector arrows
      const vxArr = state.mag2dVectorH ? getHarm('hx', 'hxIm') : getHarm('bx', 'bxIm');
      const vyArr = state.mag2dVectorH ? getHarm('hy', 'hyIm') : getHarm('by', 'byIm');
      if (state.mag2dShowVectors && vxArr && vyArr) {
        const stride = Math.max(1, Math.floor(nTris / item.maxVecs));
        let maxV = 1e-12;
        for (let t = 0; t < nTris; t += stride) {
          const m = Math.hypot(vxArr[t], vyArr[t]);
          if (m > maxV) maxV = m;
        }
        const aLen = sceneSpan * 0.065;
        let cnt = 0;
        for (let t = 0; t < nTris && cnt < item.maxVecs; t += stride) {
          const i0 = item.tris[t * 3], i1 = item.tris[t * 3 + 1], i2 = item.tris[t * 3 + 2];
          const cu = (item.nodes[i0 * 2] + item.nodes[i1 * 2] + item.nodes[i2 * 2]) / 3;
          const cv = (item.nodes[i0 * 2 + 1] + item.nodes[i1 * 2 + 1] + item.nodes[i2 * 2 + 1]) / 3;
          const wp = item.toWorld(cu, cv);
          const bu = vxArr[t], bv = vyArr[t];
          const m = Math.hypot(bu, bv);
          if (m < maxV * 0.04) continue;
          const wx = bu * item.uAxis[0] + bv * item.vAxis[0];
          const wy = bu * item.uAxis[1] + bv * item.vAxis[1];
          const wz = bu * item.uAxis[2] + bv * item.vAxis[2];
          if (!composeArrowMatrix(wp[0], wp[1], wp[2], wx, wy, wz, aLen * (0.35 + 0.65 * (m / maxV)), 0.85)) continue;
          evalColormapLinear(cmap, m / maxV, _rgb);
          _col.setRGB(_rgb[0], _rgb[1], _rgb[2]);
          item.vecShafts.setMatrixAt(cnt, _m4);
          item.vecShafts.setColorAt(cnt, _col);
          item.vecHeads.setMatrixAt(cnt, _m4);
          item.vecHeads.setColorAt(cnt, _col);
          cnt++;
        }
        item.vecShafts.count = cnt;
        item.vecHeads.count = cnt;
        item.vecShafts.instanceMatrix.needsUpdate = true;
        item.vecHeads.instanceMatrix.needsUpdate = true;
        item.vecShafts.instanceColor.needsUpdate = true;
        item.vecHeads.instanceColor.needsUpdate = true;
      } else {
        item.vecShafts.count = 0;
        item.vecHeads.count = 0;
      }
    }

    if (Number.isFinite(gMin) && Number.isFinite(gMax)) {
      colorbarsOut.push({ label: fLabel, unit: fUnit, min: gMin, max: gMax, cmap });
    }
  }

  let magDevMetricEl = null;
  function updateMagDevices(fi) {
    if (!magDeviceItems.length) return;
    for (let idx = 0; idx < magDeviceItems.length; idx++) {
      const dev = magDeviceItems[idx];
      const fr = dev.spec.frames && dev.spec.frames[Math.min(dev.spec.frames.length - 1, fi)];
      if (!fr) continue;
      dev.plunger.position.y = fr.disp || 0;
      const curGlow = Math.min(2.5, Math.abs(fr.current || 0) * 0.25);
      dev.coilMat.emissiveIntensity = 0.1 + curGlow;
      dev.fluxMat.emissiveIntensity = 0.15 + Math.min(2.0, Math.abs(fr.b || 0) * 1.2);
      const fMag = Math.abs(fr.force || 0);
      const arrowLen = dev.L * (0.2 + Math.min(1.0, fMag * 0.05));
      dev.forceArrow.scale.set(dev.r * 1.4, arrowLen * Math.sign(fr.force || 1), dev.r * 1.4);
      dev.forceArrow.visible = fMag > 1e-9;

      if (idx === 0 && magDevMetricEl) {
        magDevMetricEl.innerHTML = [
          ['Displacement', `${fmtNum(fr.disp)} m`],
          ['|B|', `${fmtNum(fr.b)} T`],
          ['|H|', `${fmtNum(fr.h)} A/m`],
          ['Flux Φ', `${fmtNum(fr.flux)} Wb`],
          ['Current I', `${fmtNum(fr.current)} A`],
          ['Inductance L', `${fmtNum(fr.inductance)} H`],
          ['EM Force', `${fmtNum(fr.force)} N`],
          ['EM Torque', `${fmtNum(fr.torque)} N·m`],
          ['Energy', `${fmtNum(fr.energy)} J`],
          ['Core / Cu Loss', `${fmtNum(fr.coreLoss)} / ${fmtNum(fr.copperLoss)} W`],
        ]
          .map(([k, v]) => `<span class="metric-k">${k}</span><span class="metric-v">${v}</span>`)
          .join('');
      }
    }
  }

  function evalNozzleField(item, fr, fieldKey) {
    const rawNames = item.spec.fieldNames || [];
    const nameOf = (entry) => (typeof entry === 'string' ? entry : (entry && entry.name) || 'Field');
    const unitOf = (entry) => (typeof entry === 'object' && entry && entry.unit ? entry.unit : '');
    const signedOf = (entry) => (typeof entry === 'object' && entry ? !!entry.signed : false);
    const getStored = (re) => {
      const i = rawNames.findIndex((n) => re.test(nameOf(n)));
      return i >= 0 && fr.fields && fr.fields[i] ? bin.read(fr.fields[i]) : null;
    };
    const ni = item.niExt;
    const nj = item.nj;
    const nc = ni * nj;

    if (fieldKey.startsWith('stored:')) {
      const idx = parseInt(fieldKey.slice(7), 10);
      const arr = fr.fields && fr.fields[idx] ? bin.read(fr.fields[idx]) : null;
      return { arr, label: nameOf(rawNames[idx]), unit: unitOf(rawNames[idx]), signed: signedOf(rawNames[idx]) };
    }
    if (fieldKey === 'speed') {
      const ux = getStored(/axial.*vel|u_x|^ux$/i);
      const uy = getStored(/vel.*y|u_r|^uy$/i);
      const uz = getStored(/vel.*z|u_t|^uz$/i);
      if (ux) {
        const out = new Float32Array(ux.length);
        for (let c = 0; c < ux.length; c++) {
          out[c] = Math.hypot(ux[c], uy ? uy[c] : 0, uz ? uz[c] : 0);
        }
        return { arr: out, label: 'Speed |u|', unit: 'm/s', signed: false };
      }
    }
    if (fieldKey === 'ur') {
      return { arr: getStored(/vel.*y|u_r|^uy$/i), label: 'Radial Velocity u_r', unit: 'm/s', signed: true };
    }
    if (fieldKey === 'utheta') {
      return { arr: getStored(/vel.*z|u_t|^uz$/i), label: 'Azimuthal Velocity u_θ', unit: 'm/s', signed: true };
    }
    if (fieldKey === 'schlieren') {
      const rho = getStored(/dens|rho/i);
      if (rho && rho.length >= nc) {
        const out = new Float32Array(nc);
        for (let i = 0; i < ni; i++) {
          const im = Math.max(0, i - 1), ip = Math.min(ni - 1, i + 1);
          const dx = Math.max(1e-7, (item.xArr[Math.min(ip, item.xArr.length - 1)] - item.xArr[Math.min(im, item.xArr.length - 1)]));
          for (let j = 0; j < nj; j++) {
            const jm = Math.max(0, j - 1), jp = Math.min(nj - 1, j + 1);
            const rLocal = item.rWall[Math.min(i, item.rWall.length - 1)] || 0.1;
            const dr = Math.max(1e-7, rLocal * ((jp - jm) / Math.max(1, nj - 1)));
            const drdx = (rho[ip * nj + j] - rho[im * nj + j]) / dx;
            const drdr = (rho[i * nj + jp] - rho[i * nj + jm]) / dr;
            out[i * nj + j] = Math.hypot(drdx, drdr);
          }
        }
        return { arr: out, label: 'Numerical Schlieren |∇ρ|', unit: 'kg/m⁴', signed: false };
      }
    }
    if (fieldKey === 'p0' || fieldKey === 't0') {
      const p = getStored(/^pressure$|static.*p/i);
      const T = getStored(/^temp/i);
      const M = getStored(/mach/i);
      const gamma = 1.25;
      if (fieldKey === 'p0' && p && M) {
        const out = new Float32Array(p.length);
        for (let c = 0; c < p.length; c++) {
          out[c] = p[c] * Math.pow(1 + 0.5 * (gamma - 1) * M[c] * M[c], gamma / (gamma - 1));
        }
        return { arr: out, label: 'Total Pressure p₀', unit: 'Pa', signed: false };
      }
      if (fieldKey === 't0' && T && M) {
        const out = new Float32Array(T.length);
        for (let c = 0; c < T.length; c++) {
          out[c] = T[c] * (1 + 0.5 * (gamma - 1) * M[c] * M[c]);
        }
        return { arr: out, label: 'Total Temperature T₀', unit: 'K', signed: false };
      }
    }
    // Fallback to first stored field
    const arr0 = fr.fields && fr.fields[0] ? bin.read(fr.fields[0]) : null;
    return { arr: arr0, label: nameOf(rawNames[0]), unit: unitOf(rawNames[0]), signed: signedOf(rawNames[0]) };
  }

  function updateNozzles(fi, colorbarsOut) {
    if (!nozzleItems.length) return;
    for (const item of nozzleItems) {
      // Mount to rigid body pose if configured
      if (item.spec.mountBody) {
        const mb = bodyItems.find((b) => b.spec.bodyId === item.spec.mountBody || b.spec.compId === item.spec.mountBody);
        if (mb) {
          item.nozRoot.position.copy(mb.mesh.position);
          item.nozRoot.quaternion.copy(mb.mesh.quaternion);
        }
      }

      const fr = item.spec.frames && item.spec.frames[Math.min(item.spec.frames.length - 1, fi)];
      if (!fr || !state.nozzleField || !(item.spec.fieldNames && item.spec.fieldNames.length)) {
        item.sliceMesh.visible = false;
        item.wallMat.vertexColors = false;
        item.wallMat.color.setHex(0xb0b8c4);
        item.wallMat.metalness = 0.78;
        item.wallMat.opacity = 0.42;
        item.wallMat.needsUpdate = true;
        continue;
      }
      const fKey = state.nozzleField === 'auto' ? 'stored:0' : state.nozzleField;
      const res = evalNozzleField(item, fr, fKey);
      if (!res.arr) {
        item.sliceMesh.visible = false;
        continue;
      }
      item.sliceMesh.visible = true;

      const cmap = res.signed && state.colormap === 'default' ? 'diverging' : state.colormap;
      const [lo, hi] = computeMinMax(res.arr, res.signed);
      const inv = 1 / Math.max(1e-12, hi - lo);
      colorbarsOut.push({ label: res.label, unit: res.unit, min: lo, max: hi, cmap });

      // Build meridional slice at state.nozzleSliceAngle (both upper +r and lower -r halves)
      const ni = Math.min(item.niExt, item.xArr.length);
      const nj = item.nj;
      const ang = (state.nozzleSliceAngle * Math.PI) / 180;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const pos = new Float32Array(ni * (2 * nj) * 3);
      const col = new Float32Array(ni * (2 * nj) * 3);

      for (let i = 0; i < ni; i++) {
        const lx = item.xArr[i] - item.xThroat;
        const rMax = item.rWall[Math.min(i, item.rWall.length - 1)];
        for (let half = 0; half < 2; half++) {
          const sign = half === 0 ? 1 : -1;
          for (let j = 0; j < nj; j++) {
            const etaV = item.eta ? item.eta[j] : j / Math.max(1, nj - 1);
            const lr = sign * rMax * etaV;
            const row = half === 0 ? nj + j : nj - 1 - j;
            const vi = i * (2 * nj) + row;
            pos[vi * 3] = lx;
            pos[vi * 3 + 1] = lr * ca;
            pos[vi * 3 + 2] = lr * sa;
            const val = res.arr[Math.min(res.arr.length - 1, i * nj + j)];
            evalColormapLinear(cmap, (val - lo) * inv, _rgb);
            col[vi * 3] = _rgb[0]; col[vi * 3 + 1] = _rgb[1]; col[vi * 3 + 2] = _rgb[2];
          }
        }
      }
      const idx = new Uint32Array((ni - 1) * (2 * nj - 1) * 6);
      let p = 0;
      for (let i = 0; i < ni - 1; i++) {
        for (let r = 0; r < 2 * nj - 1; r++) {
          const a = i * (2 * nj) + r, b = a + 1, c = a + 2 * nj, d = c + 1;
          idx[p++] = a; idx[p++] = c; idx[p++] = d;
          idx[p++] = a; idx[p++] = d; idx[p++] = b;
        }
      }
      const sg = item.sliceMesh.geometry;
      sg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      sg.setAttribute('color', new THREE.BufferAttribute(col, 3));
      sg.setIndex(new THREE.BufferAttribute(idx, 1));
      sg.computeVertexNormals();

      // Optional wall pressure coloring
      if (state.nozzleColorWall) {
        for (let i = 0; i < item.ni; i++) {
          const wallVal = res.arr[Math.min(res.arr.length - 1, i * nj + (nj - 1))];
          evalColormapLinear(cmap, (wallVal - lo) * inv, _rgb);
          for (let a = 0; a <= item.nAz; a++) {
            const vi = (i * (item.nAz + 1) + a) * 3;
            item.wallCol[vi] = _rgb[0];
            item.wallCol[vi + 1] = _rgb[1];
            item.wallCol[vi + 2] = _rgb[2];
          }
        }
        item.wallGeom.attributes.color.needsUpdate = true;
        item.wallMat.vertexColors = true;
        item.wallMat.color.setHex(0xffffff);
        item.wallMat.metalness = 0.15;
        item.wallMat.opacity = 0.85;
      } else {
        item.wallMat.vertexColors = false;
        item.wallMat.color.setHex(0xb0b8c4);
        item.wallMat.metalness = 0.78;
        item.wallMat.opacity = 0.42;
      }
      item.wallMat.needsUpdate = true;
    }
  }

  function updateWbm(colorbarsOut) {
    if (!wbmItems.length) return;
    const qty = state.wbmHoldAmp && state.wbmAnimate ? 'mag' : state.wbmQty;
    const cph = Math.cos(state.phase), sph = Math.sin(state.phase);
    const pRef = 20e-6;

    for (const item of wbmItems) {
      const valsList = item.spec.values || [];
      if (!valsList.length || !state.wbmQty) {
        if (item.cutObj) item.cutObj.mesh.visible = false;
        const lr = srgbToLinear(0.55), lg = srgbToLinear(0.62), lb = srgbToLinear(0.72);
        for (let i = 0; i < item.nV; i++) {
          item.sharedColArr[i * 3] = lr;
          item.sharedColArr[i * 3 + 1] = lg;
          item.sharedColArr[i * 3 + 2] = lb;
        }
        item.sharedColAttr.needsUpdate = true;
        continue;
      }
      if (item.cutObj) item.cutObj.mesh.visible = true;
      const fi = Math.min(valsList.length - 1, state.wbmFreqIdx);
      const re = bin.read(valsList[fi].re);
      const im = bin.read(valsList[fi].im);
      if (!re) continue;

      const out = item.curVals;
      for (let i = 0; i < item.nV; i++) {
        const rv = re[i] || 0;
        const iv = im ? im[i] || 0 : 0;
        if (qty === 'real') out[i] = rv * cph - iv * sph;
        else if (qty === 'imag') out[i] = rv * sph + iv * cph;
        else if (qty === 'mag') out[i] = Math.hypot(rv, iv);
        else if (qty === 'spl') out[i] = 20 * Math.log10(Math.max(1e-12, Math.hypot(rv, iv) / Math.SQRT2) / pRef);
        else if (qty === 'phase') out[i] = Math.atan2(iv, rv);
      }

      const signed = qty === 'real' || qty === 'imag';
      const cmap =
        qty === 'phase' ? 'phase' : signed ? 'diverging' : qty === 'spl' ? 'turbo' : state.colormap;
      const [lo, hi] = qty === 'phase' ? [-Math.PI, Math.PI] : computeMinMax(out, signed);
      const inv = 1 / Math.max(1e-12, hi - lo);

      for (let i = 0; i < item.nV; i++) {
        evalColormapLinear(cmap, (out[i] - lo) * inv, _rgb);
        item.sharedColArr[i * 3] = _rgb[0];
        item.sharedColArr[i * 3 + 1] = _rgb[1];
        item.sharedColArr[i * 3 + 2] = _rgb[2];
      }
      item.sharedColAttr.needsUpdate = true;
      if (item.cutObj) item.cutObj.mat.opacity = state.wbmPlaneAlpha;

      const freqHz = item.spec.freqs && item.spec.freqs[fi];
      const lblBase = item.spec.fieldName || 'Acoustic Pressure';
      const unit = qty === 'spl' ? 'dB' : qty === 'phase' ? 'rad' : item.spec.unit || 'Pa';
      colorbarsOut.push({
        label: freqHz ? `${lblBase} (${fmtNum(freqHz)} Hz)` : lblBase,
        unit,
        min: lo,
        max: hi,
        cmap,
      });
    }
  }

  // ── Master Scene Refresh ────────────────────────────────────────────────
  function renderColorbars(list) {
    state.colorbars = list;
    dom.colorbarStack.innerHTML = '';
    for (const cb of list.slice(0, 2)) {
      const card = document.createElement('div');
      card.className = 'colorbar-card';
      card.innerHTML = `
        <div class="colorbar-title">
          <span>${cb.label}</span>
          <span>${cb.unit ? `[${cb.unit}]` : ''}</span>
        </div>
        <div class="colorbar-bar" style="background:${colormapCssGradient(cb.cmap)}"></div>
        <div class="colorbar-ticks">
          <span>${fmtNum(cb.min)}</span>
          <span>${fmtNum(0.5 * (cb.min + cb.max))}</span>
          <span>${fmtNum(cb.max)}</span>
        </div>
      `;
      dom.colorbarStack.appendChild(card);
    }
  }

  let lastFullFrame = -1;
  function applyFrame(forceAll = false) {
    const fi = Math.max(0, Math.min(state.nFrames - 1, Math.floor(state.frameFloat)));
    const alpha = Math.max(0, Math.min(1, state.frameFloat - fi));
    state.frameIdx = fi;

    updateRigidBodies(fi, alpha);
    updateLinks(fi, alpha);
    for (const jt of jointItems) {
      if (jt.posArr && jt.posArr.length >= 6) {
        const jf = Math.min(Math.floor(jt.posArr.length / 3) - 1, fi);
        jt.dot.position.set(jt.posArr[jf * 3], jt.posArr[jf * 3 + 1], jt.posArr[jf * 3 + 2]);
        if (jt.axGrp) {
          jt.axGrp.position.copy(jt.dot.position);
          if (jt.axArr && jt.axArr.length >= (jf + 1) * 3) {
            _vDir.set(jt.axArr[jf * 3], jt.axArr[jf * 3 + 1], jt.axArr[jf * 3 + 2]);
            if (_vDir.lengthSq() > 1e-12) {
              jt.axGrp.quaternion.setFromUnitVectors(_upY, _vDir.normalize());
            }
          }
        }
      }
    }
    for (const mk of markerItems) {
      if (mk.posArr && mk.posArr.length >= 6) {
        const mf = Math.min(Math.floor(mk.posArr.length / 3) - 1, fi);
        mk.pos.set(mk.posArr[mf * 3], mk.posArr[mf * 3 + 1], mk.posArr[mf * 3 + 2]);
        mk.dot.position.copy(mk.pos);
      }
    }

    const colorbars = [];
    const discreteChanged = forceAll || fi !== lastFullFrame;
    const phaseDriven =
      (manifest.modes && manifest.modes.length && state.modeAnimate) ||
      (manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length && state.harmAnimate) ||
      (wbmItems.length && state.wbmAnimate) ||
      (mag3dItems.length && state.mag3dHarmonicAnim) ||
      (mag2dItems.length && state.mag2dHarmonicAnim);

    if (discreteChanged || phaseDriven) {
      updateFeMeshes(fi, colorbars);
      if (discreteChanged) {
        updateTerrains(fi);
        updateGlyphs(fi);
        updateParticles(fi);
        updateValvetrains(fi);
        updateArrows(fi);
        updateCfd(fi, colorbars);
        updateMagDevices(fi);
        updateNozzles(fi, colorbars);
      }
      if (discreteChanged || state.mag3dHarmonicAnim) updateMag3d(fi, colorbars);
      if (discreteChanged || state.mag2dHarmonicAnim) updateMag2d(fi, colorbars);
      if (discreteChanged || state.wbmAnimate) updateWbm(colorbars);

      if (colorbars.length > 0 || discreteChanged) {
        renderColorbars(colorbars);
      }
      lastFullFrame = fi;
    }

    updatePlaybackReadout();
    if (rtCtrl && rtCtrl.state.active) rtCtrl.markDirty();
  }

  // ── MuTracer Ray-Tracing Controller ─────────────────────────────────────
  const rtFactory =
    (typeof createMuTracerController === 'function' && createMuTracerController) ||
    (window.__OMP_RT && window.__OMP_RT.createMuTracerController);

  if (rtFactory) {
    rtCtrl = rtFactory(THREE, {
      scene,
      camera,
      controls,
      rtCanvas: dom.rtCanvas,
      getTheme: () => state.theme,
      getBoundsYMin: () => (worldBox.isEmpty() ? 0 : worldBox.min.y),
      getSceneSpan: () => sceneSpan,
      getThemeBgColor,
      onUnlitModeChange: applyUnlitDataMode,
      onStatus: (st) => {
        dom.rtPill.classList.toggle('visible', st.active || st.initializing || !!st.error);
        const pct = st.maxSamples > 0 ? Math.min(100, (st.samples / st.maxSamples) * 100) : 0;
        dom.rtProgressFill.style.width = `${pct.toFixed(1)}%`;
        dom.rtDot.className = 'rt-dot';
        if (st.error) {
          dom.rtDot.classList.add('error');
          dom.rtStatusText.textContent = `MuTracer: ${st.error}`;
        } else if (st.status === 'finished' || st.samples >= st.maxSamples) {
          dom.rtDot.classList.add('finished');
          dom.rtStatusText.textContent = `${st.backend} · ${st.samples}/${st.maxSamples} spp · converged`;
        } else {
          dom.rtStatusText.textContent = `${st.backend} · ${st.samples}/${st.maxSamples} spp · ${st.status}`;
        }
        document.getElementById('btn-mode-raster').classList.toggle('active', !st.active);
        document.getElementById('btn-mode-rt').classList.toggle('active', st.active);
      },
    });
  }

  // ── Hover Raycaster (Physics Z-up Coordinate + Field Inspector) ─────────
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const invModelMat = new THREE.Matrix4();
  let hoverActive = false;

  dom.rasterCanvas.addEventListener('pointermove', (ev) => {
    if (ev.buttons !== 0) {
      dom.tooltip.classList.remove('visible');
      return;
    }
    const rect = dom.rasterCanvas.getBoundingClientRect();
    pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObjects(pickTargets, false);
    if (!hits.length) {
      if (hoverActive) {
        dom.tooltip.classList.remove('visible');
        hoverActive = false;
      }
      return;
    }
    const hit = hits[0];
    invModelMat.copy(modelRoot.matrixWorld).invert();
    const pPhys = hit.point.clone().applyMatrix4(invModelMat);

    let fieldHtml = '';
    const fe = hit.object.userData && hit.object.userData.feItem;
    if (fe && fe.hasActiveScalar && hit.face) {
      const val =
        (fe.curScalarPerVert[hit.face.a] +
          fe.curScalarPerVert[hit.face.b] +
          fe.curScalarPerVert[hit.face.c]) /
        3;
      fieldHtml = `<div class="tt-row"><span>${fe.activeScalarLabel}</span><span class="tt-val">${fmtNum(val)} ${fe.activeScalarUnit}</span></div>`;
    }

    dom.tooltip.innerHTML = `
      <div class="tt-name">${hit.object.userData.ompLabel || hit.object.name || 'Entity'}</div>
      <div class="tt-row"><span>XYZ</span><span>(${fmtNum(pPhys.x)}, ${fmtNum(pPhys.y)}, ${fmtNum(pPhys.z)})</span></div>
      ${fieldHtml}
    `;
    const tx = Math.min(rect.width - 210, ev.clientX - rect.left + 14);
    const ty = Math.min(rect.height - 70, ev.clientY - rect.top + 14);
    dom.tooltip.style.left = `${Math.max(8, tx)}px`;
    dom.tooltip.style.top = `${Math.max(8, ty)}px`;
    dom.tooltip.classList.add('visible');
    hoverActive = true;
  });

  dom.rasterCanvas.addEventListener('pointerleave', () => {
    dom.tooltip.classList.remove('visible');
    hoverActive = false;
  });

  // ── Generic Tri-Axis Orientation Gizmo ──────────────────────────────────
  const gizmoCtx = dom.gizmoCanvas.getContext('2d');
  const gizmoAxes = [
    { key: '+x', lbl: 'X', dir: new THREE.Vector3(1, 0, 0), col: '#ef4444' },
    { key: '-x', lbl: '', dir: new THREE.Vector3(-1, 0, 0), col: '#991b1b' },
    { key: '+y', lbl: 'Y', dir: new THREE.Vector3(0, 1, 0), col: '#22c55e' },
    { key: '-y', lbl: '', dir: new THREE.Vector3(0, -1, 0), col: '#166534' },
    { key: '+z', lbl: 'Z', dir: new THREE.Vector3(0, 0, 1), col: '#3b82f6' },
    { key: '-z', lbl: '', dir: new THREE.Vector3(0, 0, -1), col: '#1e40af' },
  ];
  let gizmoProjected = [];

  function drawOrientationGizmo() {
    const w = dom.gizmoCanvas.width;
    const h = dom.gizmoCanvas.height;
    const cx = w * 0.5, cy = h * 0.5, R = w * 0.34;
    gizmoCtx.clearRect(0, 0, w, h);

    // Soft circular plate
    gizmoCtx.beginPath();
    gizmoCtx.arc(cx, cy, w * 0.45, 0, Math.PI * 2);
    gizmoCtx.fillStyle = state.theme === 'light' ? 'rgba(248,250,253,0.72)' : 'rgba(20,25,34,0.68)';
    gizmoCtx.fill();
    gizmoCtx.strokeStyle = state.theme === 'light' ? 'rgba(15,23,42,0.14)' : 'rgba(255,255,255,0.12)';
    gizmoCtx.lineWidth = 2;
    gizmoCtx.stroke();

    const invCamQ = camera.quaternion.clone().invert();
    gizmoProjected = gizmoAxes.map((ax) => {
      const worldDir = ax.dir.clone().applyQuaternion(modelRoot.quaternion);
      const viewDir = worldDir.applyQuaternion(invCamQ);
      return {
        ...ax,
        px: cx + viewDir.x * R,
        py: cy - viewDir.y * R,
        pz: viewDir.z,
      };
    });
    gizmoProjected.sort((a, b) => a.pz - b.pz);

    for (const a of gizmoProjected) {
      if (a.lbl) {
        gizmoCtx.beginPath();
        gizmoCtx.moveTo(cx, cy);
        gizmoCtx.lineTo(a.px, a.py);
        gizmoCtx.strokeStyle = a.col;
        gizmoCtx.lineWidth = 3;
        gizmoCtx.stroke();
      }
      const rad = a.lbl ? 13 : 8;
      gizmoCtx.beginPath();
      gizmoCtx.arc(a.px, a.py, rad, 0, Math.PI * 2);
      gizmoCtx.fillStyle = a.col;
      gizmoCtx.fill();
      if (a.lbl) {
        gizmoCtx.fillStyle = '#ffffff';
        gizmoCtx.font = 'bold 15px -apple-system, sans-serif';
        gizmoCtx.textAlign = 'center';
        gizmoCtx.textBaseline = 'middle';
        gizmoCtx.fillText(a.lbl, a.px, a.py + 1);
      }
    }
  }

  dom.gizmoCanvas.addEventListener('click', (ev) => {
    const rect = dom.gizmoCanvas.getBoundingClientRect();
    const sx = ((ev.clientX - rect.left) / rect.width) * dom.gizmoCanvas.width;
    const sy = ((ev.clientY - rect.top) / rect.height) * dom.gizmoCanvas.height;
    let best = null, bestD = 26;
    for (const a of gizmoProjected) {
      const d = Math.hypot(a.px - sx, a.py - sy);
      if (d < bestD) {
        bestD = d;
        best = a;
      }
    }
    setCameraPreset(best ? best.key : 'iso');
  });

  // Update projected 2D marker labels
  function updateMarkerLabels() {
    if (!markerItems.length) return;
    const w = dom.viewport.clientWidth;
    const h = dom.viewport.clientHeight;
    for (const m of markerItems) {
      const grpVis = m.dot.parent ? m.dot.parent.visible : true;
      if (!state.showMarkers || !grpVis) {
        m.lbl.style.display = 'none';
        continue;
      }
      const p = m.pos.clone().applyMatrix4(modelRoot.matrixWorld).project(camera);
      if (p.z > 1 || p.z < -1) {
        m.lbl.style.display = 'none';
        continue;
      }
      m.lbl.style.display = 'block';
      m.lbl.style.left = `${(p.x * 0.5 + 0.5) * w}px`;
      m.lbl.style.top = `${(-p.y * 0.5 + 0.5) * h}px`;
    }
  }

  // ── Sidebar UI Construction (Auto-hides empty domain sections) ──────────
  function addSection(title, open = true) {
    const det = document.createElement('details');
    det.className = 'sec';
    if (open) det.open = true;
    const sum = document.createElement('summary');
    sum.textContent = title;
    const body = document.createElement('div');
    body.className = 'sec-body';
    det.append(sum, body);
    dom.sidebar.appendChild(det);
    return body;
  }

  function addSelect(parent, label, options, value, onChange) {
    const row = document.createElement('div');
    row.className = 'ctrl-row';
    const lbl = document.createElement('span');
    lbl.className = 'ctrl-label';
    lbl.textContent = label;
    const sel = document.createElement('select');
    sel.className = 'ctrl-select';
    for (const [val, txt] of options) {
      const o = document.createElement('option');
      o.value = val;
      o.textContent = txt;
      if (String(val) === String(value)) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener('change', () => onChange(sel.value));
    row.append(lbl, sel);
    parent.appendChild(row);
    return sel;
  }

  function addSlider(parent, label, min, max, step, value, fmt, onInput) {
    const row = document.createElement('div');
    row.className = 'ctrl-row';
    const lbl = document.createElement('span');
    lbl.className = 'ctrl-label';
    lbl.textContent = label;
    const rng = document.createElement('input');
    rng.type = 'range';
    rng.className = 'ctrl-range';
    rng.min = min;
    rng.max = max;
    rng.step = step;
    rng.value = value;
    const val = document.createElement('span');
    val.className = 'ctrl-val';
    val.textContent = fmt ? fmt(value) : String(value);
    rng.addEventListener('input', () => {
      const n = parseFloat(rng.value);
      val.textContent = fmt ? fmt(n) : String(n);
      onInput(n);
    });
    row.append(lbl, rng, val);
    parent.appendChild(row);
    return { rng, val };
  }

  function addCheckbox(parent, label, checked, onChange) {
    const lbl = document.createElement('label');
    lbl.className = 'ctrl-check';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = !!checked;
    cb.addEventListener('change', () => onChange(cb.checked));
    lbl.append(cb, document.createTextNode(label));
    parent.appendChild(lbl);
    return cb;
  }

  // 1. Display Section
  {
    const sec = addSection('Display & Colormap', true);
    addSelect(
      sec,
      'Colormap',
      [
        ['viridis', 'Viridis (Default)'],
        ['turbo', 'Turbo'],
        ['diverging', 'Diverging (RdBu)'],
        ['phase', 'Phase (Cyclic)'],
        ['default', 'Classic (Rainbow)'],
      ],
      state.colormap,
      (v) => {
        state.colormap = v;
        applyFrame(true);
      }
    );
    if (jointAxisObjs.length) {
      addCheckbox(sec, 'Show Joint Axes', state.showJointAxes, (v) => {
        state.showJointAxes = v;
        for (const o of jointAxisObjs) o.visible = v;
        if (rtCtrl) rtCtrl.markDirty();
      });
    }
    if (markerItems.length) {
      addCheckbox(sec, 'Show Marker Labels', state.showMarkers, (v) => {
        state.showMarkers = v;
      });
    }
  }

  // 2. Ray Tracing (MuTracer) Section
  if (rtCtrl) {
    const sec = addSection('Ray Tracing (MuTracer)', config && config.mode === 'raytraced');
    addSelect(
      sec,
      'Color Mode',
      [
        ['data', 'Data (Linear)'],
        ['cinematic', 'Cinematic (AgX)'],
        ['unlit', 'Unlit Data'],
      ],
      rtCtrl.state.colorMode,
      (v) => rtCtrl.setColorMode(v)
    );
    addSelect(
      sec,
      'Environment',
      [
        ['studio', 'Studio Softbox'],
        ['sky_noon', 'Procedural Sky (Noon)'],
        ['sky_golden', 'Procedural Sky (Golden)'],
        ['dark_lab', 'Dark Lab'],
      ],
      rtCtrl.state.envPreset,
      (v) => rtCtrl.setEnvPreset(v)
    );
    addSelect(
      sec,
      'Denoiser',
      [
        ['jnlm', 'JNLM (Fast, WebGPU+WebGL2)'],
        ['oidn_small', 'OIDN Small (WebGPU)'],
        ['oidn_standard', 'OIDN Standard (WebGPU)'],
        ['off', 'Off'],
      ],
      rtCtrl.state.denoiser,
      (v) => rtCtrl.applyDenoiser(v)
    );
    addSelect(
      sec,
      'Max SPP',
      [
        ['64', '64 spp'],
        ['128', '128 spp'],
        ['256', '256 spp'],
        ['512', '512 spp'],
      ],
      String(rtCtrl.state.maxSamples),
      (v) => rtCtrl.setMaxSamples(parseInt(v, 10))
    );
    addSlider(sec, 'Bounces', 2, 8, 1, rtCtrl.state.bounces, (n) => String(n), (n) => rtCtrl.setBounces(n));
    addSlider(sec, 'Exposure', 0.3, 2.5, 0.05, rtCtrl.state.exposure, (n) => n.toFixed(2), (n) => rtCtrl.setExposure(n));
    addCheckbox(sec, 'Ground Shadow Catcher', rtCtrl.state.shadowCatcher, (v) => rtCtrl.setShadowCatcher(v));
  }

  // 3. FE / Field Section
  if (
    feItems.length &&
    (feFieldList.length > 0 || feHasDisp) &&
    !(manifest.modes && manifest.modes.length) &&
    !(manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length)
  ) {
    const sec = addSection('Finite Element Fields', true);
    const opts = [['none', 'None (Material Color)']];
    if (feHasDisp) opts.push(['disp', 'Displacement |u| [m]']);
    for (const sc of feFieldList) {
      opts.push([sc.key, sc.unit ? `${sc.label} [${sc.unit}]` : sc.label]);
    }
    addSelect(sec, 'Field', opts, state.feField, (v) => {
      state.feField = v;
      applyFrame(true);
    });
    if (feHasDisp) {
      addSlider(sec, 'Deform Scale', 0, 20, 0.1, state.dispScale, (n) => `${n.toFixed(1)}×`, (n) => {
        state.dispScale = n;
        applyFrame(true);
      });
    }
  }

  // 4. Vectors & Contacts Section
  if (arrowSys) {
    const hasMetaArrows = Array.isArray(arrowSys.spec.meta) && arrowSys.spec.meta.length > 0;
    const hasContactArrows = Array.isArray(arrowSys.spec.contacts) && arrowSys.spec.contacts.length > 0;
    if (hasMetaArrows || hasContactArrows) {
      const sec = addSection('Forces, Moments & Contacts', false);
      if (hasMetaArrows) {
        addCheckbox(sec, 'Show Forces', state.showForces, (v) => {
          state.showForces = v;
          applyFrame(true);
        });
        addCheckbox(sec, 'Show Moments', state.showMoments, (v) => {
          state.showMoments = v;
          applyFrame(true);
        });
      }
      if (hasContactArrows) {
        addCheckbox(sec, 'Show Contacts', state.showContacts, (v) => {
          state.showContacts = v;
          applyFrame(true);
        });
      }
      addSelect(
        sec,
        'Component',
        [
          ['mag', 'Magnitude |v|'],
          ['x', 'X'],
          ['y', 'Y'],
          ['z', 'Z'],
        ],
        state.arrowComp,
        (v) => {
          state.arrowComp = v;
          applyFrame(true);
        }
      );
      addSlider(sec, 'Vector Scale', 0.2, 4.0, 0.1, state.arrowScale, (n) => `${n.toFixed(1)}×`, (n) => {
        state.arrowScale = n;
        applyFrame(true);
      });
    }
  }

  // 5. CFD 3D Section
  if (cfdItems.length) {
    const allCfdFieldOpts = [
      ['speed', 'Speed |u| [m/s]'],
      ['ux', 'Velocity u_x [m/s]'],
      ['uy', 'Velocity u_y [m/s]'],
      ['uz', 'Velocity u_z [m/s]'],
      ['p', 'Gauge Pressure [Pa]'],
      ['vort', 'Vorticity |ω| [1/s]'],
      ['q', 'Q-Criterion [1/s²]'],
      ['temp', 'Temperature [K]'],
      ...cfdExtrasCatalogue.map((e) => [`extra:${e.name}`, e.unit ? `${e.name} [${e.unit}]` : e.name]),
    ];
    const hasExplicitCfd = cfdItems.some((c) => Array.isArray(c.spec.enabledFields));
    const cfdEnabledSet = new Set();
    if (hasExplicitCfd) {
      for (const c of cfdItems) {
        for (const k of c.spec.enabledFields || []) cfdEnabledSet.add(k);
      }
    }
    const cfdFieldOpts = hasExplicitCfd
      ? allCfdFieldOpts.filter(([k]) => cfdEnabledSet.has(k))
      : allCfdFieldOpts;

    if (rawInitField.startsWith('cfd:')) {
      const req = rawInitField.slice(4);
      const match = cfdFieldOpts.find(
        ([k]) =>
          k.toLowerCase() === req.toLowerCase() ||
          k.toLowerCase() === `extra:${req}`.toLowerCase() ||
          (k.startsWith('extra:') && k.slice(6).toLowerCase().replace(/[^a-z0-9]+/g, '_') === req.toLowerCase())
      );
      if (match) state.cfdField = match[0];
    }
    if (cfdFieldOpts.length > 0) {
      if (!cfdFieldOpts.some(([k]) => k === state.cfdField)) state.cfdField = cfdFieldOpts[0][0];
      if (!cfdFieldOpts.some(([k]) => k === state.cfdIsoColorField)) state.cfdIsoColorField = cfdFieldOpts[0][0];
    } else {
      state.cfdField = '';
      state.cfdIsoColorField = '';
    }

    const cfdHasVelVec = cfdItems.some((c) =>
      (c.spec.frames || []).some((fr) => fr.vol && fr.vol.ux && fr.vol.uy)
    );
    const cfdHasParticles = cfdItems.some((c) =>
      (c.spec.frames || []).some((fr) => Array.isArray(fr.particles) && fr.particles.length > 0)
    );

    const sec = addSection('CFD 3D Flow', true);
    if (cfdFieldOpts.length > 0) {
      addSelect(sec, 'Field', cfdFieldOpts, state.cfdField, (v) => {
        state.cfdField = v;
        applyFrame(true);
      });
    }
    addCheckbox(sec, 'Domain Wire Box', state.cfdShowBox, (v) => {
      state.cfdShowBox = v;
      applyFrame(true);
    });
    if (cfdFieldOpts.length > 0) {
      addCheckbox(sec, '2D Output Plane', state.cfdShowPlane, (v) => {
        state.cfdShowPlane = v;
        applyFrame(true);
      });
      addCheckbox(sec, '3D Volume Cut Slice', state.cfdShowSlice, (v) => {
        state.cfdShowSlice = v;
        applyFrame(true);
      });
      addSelect(sec, 'Slice Axis', [['0', 'X'], ['1', 'Y'], ['2', 'Z']], String(state.cfdSliceAxis), (v) => {
        state.cfdSliceAxis = parseInt(v, 10);
        applyFrame(true);
      });
      addSlider(sec, 'Slice Pos', 0, 1, 0.01, state.cfdSliceFrac, (n) => `${Math.round(n * 100)}%`, (n) => {
        state.cfdSliceFrac = n;
        applyFrame(true);
      });
      addSlider(sec, 'Slice Opacity', 0.1, 1, 0.05, state.cfdSliceAlpha, (n) => n.toFixed(2), (n) => {
        state.cfdSliceAlpha = n;
        applyFrame(true);
      });
      addCheckbox(sec, 'Isosurface (Marching Tets)', state.cfdShowIso, (v) => {
        state.cfdShowIso = v;
        applyFrame(true);
      });
      addSlider(sec, 'Iso Level', 0.05, 0.95, 0.01, state.cfdIsoFrac, (n) => `${Math.round(n * 100)}%`, (n) => {
        state.cfdIsoFrac = n;
        applyFrame(true);
      });
      addSelect(sec, 'Iso Color By', cfdFieldOpts, state.cfdIsoColorField, (v) => {
        state.cfdIsoColorField = v;
        applyFrame(true);
      });
      addSlider(sec, 'Iso Opacity', 0.15, 1, 0.05, state.cfdIsoAlpha, (n) => n.toFixed(2), (n) => {
        state.cfdIsoAlpha = n;
        applyFrame(true);
      });
    }
    if (cfdHasVelVec) {
      addCheckbox(sec, '3D Velocity Vectors', state.cfdShowVectors, (v) => {
        state.cfdShowVectors = v;
        applyFrame(true);
      });
      addCheckbox(sec, '3D RK2 Streamlines', state.cfdShowStreamlines, (v) => {
        state.cfdShowStreamlines = v;
        applyFrame(true);
      });
    }
    if (cfdHasParticles) {
      addCheckbox(sec, 'Lagrangian Particles', state.cfdShowParticles, (v) => {
        state.cfdShowParticles = v;
        applyFrame(true);
      });
    }
  }

  // 6. Magnetics 3D Section
  if (mag3dItems.length) {
    const allMag3dOpts = [
      ['bMag', '|B| [T]'],
      ['bx', 'B_x [T]'],
      ['by', 'B_y [T]'],
      ['bz', 'B_z [T]'],
      ['hMag', '|H| [A/m]'],
      ['hx', 'H_x [A/m]'],
      ['hy', 'H_y [A/m]'],
      ['hz', 'H_z [A/m]'],
      ['jMag', '|J| [A/m²]'],
      ['loss', 'Loss Density [W/m³]'],
      ['energy', 'Energy Density [J/m³]'],
      ['phi', 'Potential φ [A]'],
    ];
    const hasExplicitM3 = mag3dItems.some((m) => Array.isArray(m.spec.enabledFields));
    const m3Enabled = new Set();
    if (hasExplicitM3) {
      for (const m of mag3dItems) {
        for (const k of m.spec.enabledFields || []) m3Enabled.add(k);
      }
    }
    const mag3dOpts = hasExplicitM3 ? allMag3dOpts.filter(([k]) => m3Enabled.has(k)) : allMag3dOpts;

    if (rawInitField.startsWith('mag3d:')) {
      const reqNorm = rawInitField.slice(6).toLowerCase().replace(/_/g, '');
      const match = mag3dOpts.find(([k]) => k.toLowerCase() === reqNorm);
      if (match) state.mag3dField = match[0];
    }
    if (mag3dOpts.length > 0) {
      if (!mag3dOpts.some(([k]) => k === state.mag3dField)) state.mag3dField = mag3dOpts[0][0];
    } else {
      state.mag3dField = '';
    }

    const m3HasBVec = mag3dItems.some((m) =>
      (m.spec.frames || []).some((fr) => fr.bx && fr.by && fr.bz)
    );
    const m3HasHVec = mag3dItems.some((m) =>
      (m.spec.frames || []).some((fr) => fr.hx && fr.hy && fr.hz)
    );
    const m3HasHarm = mag3dItems.some((m) =>
      (m.spec.frames || []).some((fr) => fr.bxIm || fr.byIm || fr.bzIm)
    );
    if (!m3HasBVec && m3HasHVec) state.mag3dVectorH = true;

    if (mag3dOpts.length > 0) {
      const sec = addSection('Magnetics 3D', true);
      addSelect(sec, 'Field', mag3dOpts, state.mag3dField, (v) => {
        state.mag3dField = v;
        applyFrame(true);
      });
      addCheckbox(sec, 'Surface Heatmap', state.mag3dShowSurf, (v) => {
        state.mag3dShowSurf = v;
        applyFrame(true);
      });
      addCheckbox(sec, 'Skip Air Surface', state.mag3dSkipAir, (v) => {
        state.mag3dSkipAir = v;
        applyFrame(true);
      });
      addCheckbox(sec, 'Cut Slice Plane', state.mag3dShowSlice, (v) => {
        state.mag3dShowSlice = v;
        applyFrame(true);
      });
      addSelect(sec, 'Slice Axis', [['0', 'X'], ['1', 'Y'], ['2', 'Z']], String(state.mag3dSliceAxis), (v) => {
        state.mag3dSliceAxis = parseInt(v, 10);
        applyFrame(true);
      });
      addSlider(sec, 'Slice Pos', 0, 1, 0.01, state.mag3dSliceFrac, (n) => `${Math.round(n * 100)}%`, (n) => {
        state.mag3dSliceFrac = n;
        applyFrame(true);
      });
      addSlider(sec, 'Slice Opacity', 0.1, 1, 0.05, state.mag3dSliceAlpha, (n) => n.toFixed(2), (n) => {
        state.mag3dSliceAlpha = n;
        applyFrame(true);
      });
      addCheckbox(sec, '|B| Isosurface', state.mag3dShowIso, (v) => {
        state.mag3dShowIso = v;
        applyFrame(true);
      });
      addSlider(sec, 'Iso Threshold', 0.05, 0.95, 0.01, state.mag3dIsoFrac, (n) => `${Math.round(n * 100)}%`, (n) => {
        state.mag3dIsoFrac = n;
        applyFrame(true);
      });
      if (m3HasBVec || m3HasHVec) {
        addCheckbox(sec, 'B / H Vector Arrows', state.mag3dShowVectors, (v) => {
          state.mag3dShowVectors = v;
          applyFrame(true);
        });
        if (m3HasBVec && m3HasHVec) {
          addCheckbox(sec, 'Use H Vectors', state.mag3dVectorH, (v) => {
            state.mag3dVectorH = v;
            applyFrame(true);
          });
        }
        addCheckbox(sec, '3D RK4 B-Streamlines', state.mag3dShowStreamlines, (v) => {
          state.mag3dShowStreamlines = v;
          applyFrame(true);
        });
      }
      if (m3HasHarm) {
        addCheckbox(sec, 'Animate AC Harmonic Phase', state.mag3dHarmonicAnim, (v) => {
          state.mag3dHarmonicAnim = v;
          applyFrame(true);
        });
      }
    }
  }

  // 7. Magnetics 2D & Devices Section
  if (mag2dItems.length || magDeviceItems.length) {
    let mag2dOpts = [];
    let m2HasAz = false;
    let m2HasVec = false;
    let m2HasHarm = false;
    if (mag2dItems.length) {
      const axi = mag2dItems[0].spec.axisymmetric;
      const allMag2dOpts = [
        ['bMag', '|B| [T]'],
        ['bx', axi ? 'B_r [T]' : 'B_x [T]'],
        ['by', axi ? 'B_z [T]' : 'B_y [T]'],
        ['hMag', '|H| [A/m]'],
        ['hx', axi ? 'H_r [A/m]' : 'H_x [A/m]'],
        ['hy', axi ? 'H_z [A/m]' : 'H_y [A/m]'],
        ['az', axi ? 'Flux r·A_φ' : 'Vector Potential A_z'],
        ['jMag', axi ? '|J_φ| [A/m²]' : '|J_z| [A/m²]'],
        ['loss', 'Loss Density [W/m³]'],
        ['energy', 'Energy Density [J/m³]'],
      ];
      const hasExplicitM2 = mag2dItems.some((m) => Array.isArray(m.spec.enabledFields));
      const m2Enabled = new Set();
      if (hasExplicitM2) {
        for (const m of mag2dItems) {
          for (const k of m.spec.enabledFields || []) m2Enabled.add(k);
        }
      }
      mag2dOpts = hasExplicitM2 ? allMag2dOpts.filter(([k]) => m2Enabled.has(k)) : allMag2dOpts;

      if (rawInitField.startsWith('mag2d:')) {
        const reqNorm = rawInitField.slice(6).toLowerCase().replace(/_/g, '');
        const match = mag2dOpts.find(([k]) => k.toLowerCase() === reqNorm);
        if (match) state.mag2dField = match[0];
      }
      if (mag2dOpts.length > 0) {
        if (!mag2dOpts.some(([k]) => k === state.mag2dField)) state.mag2dField = mag2dOpts[0][0];
      } else {
        state.mag2dField = '';
      }

      m2HasAz = mag2dItems.some((m) => (m.spec.frames || []).some((fr) => !!fr.az));
      m2HasVec = mag2dItems.some((m) =>
        (m.spec.frames || []).some((fr) => (fr.bx && fr.by) || (fr.hx && fr.hy))
      );
      m2HasHarm = mag2dItems.some((m) =>
        (m.spec.frames || []).some((fr) => fr.azIm || fr.bxIm || fr.byIm || fr.hxIm || fr.hyIm)
      );
    }

    if (mag2dOpts.length > 0 || magDeviceItems.length) {
      const sec = addSection('Magnetics 2D & Actuators', true);
      if (mag2dOpts.length > 0) {
        addSelect(sec, 'Field', mag2dOpts, state.mag2dField, (v) => {
          state.mag2dField = v;
          applyFrame(true);
        });
        if (m2HasAz) {
          addCheckbox(sec, 'Iso-Flux Contours', state.mag2dShowContours, (v) => {
            state.mag2dShowContours = v;
            applyFrame(true);
          });
        }
        if (m2HasVec) {
          addCheckbox(sec, 'B / H Vector Arrows', state.mag2dShowVectors, (v) => {
            state.mag2dShowVectors = v;
            applyFrame(true);
          });
        }
        if (m2HasHarm) {
          addCheckbox(sec, 'Animate AC Phase', state.mag2dHarmonicAnim, (v) => {
            state.mag2dHarmonicAnim = v;
            applyFrame(true);
          });
        }
      }
      if (magDeviceItems.length) {
        magDevMetricEl = document.createElement('div');
        magDevMetricEl.className = 'metric-grid';
        sec.appendChild(magDevMetricEl);
      }
    }
  }

  // 8. Rocket Nozzle 3D Section
  if (nozzleItems.length) {
    const names = nozzleItems[0].spec.fieldNames || [];
    const nameStr = (n) => (typeof n === 'string' ? n : (n && n.name) || '');
    const hasNozName = (re) => names.some((n) => re.test(nameStr(n)));
    const opts = names.map((n, i) => {
      const lbl = nameStr(n) || `Field ${i}`;
      const u = typeof n === 'object' && n && n.unit ? ` [${n.unit}]` : '';
      return [`stored:${i}`, `${lbl}${u}`];
    });
    if (hasNozName(/axial.*vel|u_x|^ux$/i)) opts.push(['speed', 'Speed |u| [m/s]']);
    if (hasNozName(/vel.*y|u_r|^uy$/i)) opts.push(['ur', 'Radial u_r [m/s]']);
    if (hasNozName(/vel.*z|u_t|^uz$/i)) opts.push(['utheta', 'Azimuthal u_θ [m/s]']);
    if (hasNozName(/dens|rho/i)) opts.push(['schlieren', 'Numerical Schlieren |∇ρ|']);
    if (hasNozName(/^pressure$|static.*p/i) && hasNozName(/mach/i)) opts.push(['p0', 'Total Pressure p₀ [Pa]']);
    if (hasNozName(/^temp/i) && hasNozName(/mach/i)) opts.push(['t0', 'Total Temperature T₀ [K]']);

    if (rawInitField.startsWith('nozzle:')) {
      const reqSlug = rawInitField.slice(7).toLowerCase();
      const idx = names.findIndex(
        (n) => nameStr(n).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') === reqSlug
      );
      if (idx >= 0) state.nozzleField = `stored:${idx}`;
    }
    if (opts.length > 0) {
      if (state.nozzleField === 'auto' || !opts.some(([k]) => k === state.nozzleField)) {
        state.nozzleField = opts[0][0];
      }
      const sec = addSection('Rocket Nozzle 3D', true);
      addSelect(sec, 'Field', opts, state.nozzleField, (v) => {
        state.nozzleField = v;
        applyFrame(true);
      });
      addSlider(sec, 'Slice Azimuth', 0, 360, 1, state.nozzleSliceAngle, (n) => `${n}°`, (n) => {
        state.nozzleSliceAngle = n;
        applyFrame(true);
      });
      addCheckbox(sec, 'Color Nozzle Wall', state.nozzleColorWall, (v) => {
        state.nozzleColorWall = v;
        applyFrame(true);
      });
    } else {
      state.nozzleField = '';
    }
  }

  // 9. WBM / Acoustic Complex Fields Section
  if (wbmItems.length) {
    const allWbmOpts = [
      ['real', 'Real Re(p e^{jωt})'],
      ['imag', 'Imaginary Im(p)'],
      ['mag', 'Magnitude |p|'],
      ['spl', 'SPL [dB]'],
      ['phase', 'Phase [rad]'],
    ];
    const hasExplicitWbm = wbmItems.some((w) => Array.isArray(w.spec.enabledQuantities));
    const wbmEnabled = new Set();
    if (hasExplicitWbm) {
      for (const w of wbmItems) {
        for (const q of w.spec.enabledQuantities || []) wbmEnabled.add(q);
      }
    }
    const anyPressure = wbmItems.some((w) => w.spec.isPressure !== false);
    const wbmQtyOpts = hasExplicitWbm
      ? allWbmOpts.filter(([k]) => wbmEnabled.has(k))
      : allWbmOpts.filter(([k]) => k !== 'spl' || anyPressure);

    if (rawInitField.startsWith('wbm:')) {
      const req = rawInitField.slice(4).toLowerCase();
      const match = wbmQtyOpts.find(([k]) => k === req);
      if (match) state.wbmQty = match[0];
    }
    if (wbmQtyOpts.length > 0) {
      if (!wbmQtyOpts.some(([k]) => k === state.wbmQty)) state.wbmQty = wbmQtyOpts[0][0];
      const hasPhaseQty = wbmQtyOpts.some(([k]) => k === 'real' || k === 'imag');
      if (!hasPhaseQty) state.wbmAnimate = false;

      const sec = addSection('Acoustic / WBM Field', true);
      const freqs = wbmItems[0].spec.freqs || [];
      if (freqs.length > 1) {
        addSelect(
          sec,
          'Frequency',
          freqs.map((f, i) => [String(i), `${fmtNum(f)} Hz`]),
          String(state.wbmFreqIdx),
          (v) => {
            state.wbmFreqIdx = parseInt(v, 10);
            applyFrame(true);
          }
        );
      }
      addSelect(sec, 'Quantity', wbmQtyOpts, state.wbmQty, (v) => {
        state.wbmQty = v;
        applyFrame(true);
      });
      addSlider(sec, 'Cut Opacity', 0.1, 1, 0.05, state.wbmPlaneAlpha, (n) => n.toFixed(2), (n) => {
        state.wbmPlaneAlpha = n;
        applyFrame(true);
      });
      if (hasPhaseQty) {
        addCheckbox(sec, 'Animate Phase (ωt)', state.wbmAnimate, (v) => {
          state.wbmAnimate = v;
        });
        addCheckbox(sec, 'Hold Peak |p|', state.wbmHoldAmp, (v) => {
          state.wbmHoldAmp = v;
          applyFrame(true);
        });
      }
    } else {
      state.wbmQty = '';
      state.wbmAnimate = false;
    }
  }

  // 10. Modal / Buckling Section
  if (manifest.modes && manifest.modes.length) {
    const sec = addSection('Modal / Buckling Modes', true);
    const listEl = document.createElement('div');
    listEl.className = 'mode-list';
    const modeBtns = [];
    manifest.modes.forEach((m, i) => {
      const btn = document.createElement('button');
      btn.className = 'mode-item' + (i === state.modeIdx ? ' active' : '');
      const valStr = m.isBuckling ? `λ = ${fmtNum(m.lambda)}` : `${fmtNum(m.freq)} Hz`;
      const dampStr = Number.isFinite(m.damping) ? ` ζ=${fmtNum(m.damping)}` : '';
      btn.innerHTML = `<span>#${m.index !== undefined ? m.index : i + 1}</span><span>${valStr}${dampStr}</span>`;
      btn.addEventListener('click', () => {
        state.modeIdx = i;
        modeBtns.forEach((b, k) => b.classList.toggle('active', k === i));
        applyFrame(true);
      });
      modeBtns.push(btn);
      listEl.appendChild(btn);
    });
    sec.appendChild(listEl);
    addSlider(sec, 'Amplitude', 0.1, 5.0, 0.1, state.modeScale, (n) => `${n.toFixed(1)}×`, (n) => {
      state.modeScale = n;
      applyFrame(true);
    });
    addCheckbox(sec, 'Animate Cycle', state.modeAnimate, (v) => {
      state.modeAnimate = v;
    });
  }

  // 11. Harmonic FRF Section
  if (manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length) {
    const sec = addSection('Harmonic Response (FRF)', true);
    addSelect(
      sec,
      'Frequency',
      manifest.harmonics.freqs.map((f, i) => [String(i), `${fmtNum(f)} Hz`]),
      String(state.harmFreqIdx),
      (v) => {
        state.harmFreqIdx = parseInt(v, 10);
        applyFrame(true);
      }
    );
    addSelect(
      sec,
      'Field',
      [
        ['disp', 'Displacement'],
        ['stress', 'Stress'],
        ['temp', 'Temperature'],
        ['scalar', 'Scalar'],
        ['none', 'None'],
      ],
      state.harmField,
      (v) => {
        state.harmField = v;
        applyFrame(true);
      }
    );
    addSelect(
      sec,
      'Component',
      [
        ['mag', '|u|'],
        ['x', 'u_x'],
        ['y', 'u_y'],
        ['z', 'u_z'],
      ],
      state.harmComp,
      (v) => {
        state.harmComp = v;
        applyFrame(true);
      }
    );
    addSelect(
      sec,
      'Quantity',
      [
        ['mag', 'Magnitude |X|'],
        ['real', 'Real Re(X e^{jωt})'],
        ['imag', 'Imaginary Im(X)'],
        ['phase', 'Phase [rad]'],
      ],
      state.harmQty,
      (v) => {
        state.harmQty = v;
        applyFrame(true);
      }
    );
    addSlider(sec, 'Deform Scale', 0, 10, 0.1, state.harmScale, (n) => `${n.toFixed(1)}×`, (n) => {
      state.harmScale = n;
      applyFrame(true);
    });
    addCheckbox(sec, 'Animate Phase (ωt)', state.harmAnimate, (v) => {
      state.harmAnimate = v;
    });
    addCheckbox(sec, 'Hold Peak |X|', state.harmHoldAmp, (v) => {
      state.harmHoldAmp = v;
      applyFrame(true);
    });
  }

  // 12. Components Visibility Tree (Sorted Alphabetically)
  {
    const entries = Array.from(compGroups.entries()).sort((a, b) =>
      (a[1].name || a[0]).localeCompare(b[1].name || b[0])
    );
    if (entries.length > 0) {
      const sec = addSection(`Components (${entries.length})`, false);
      const list = document.createElement('div');
      list.className = 'comp-list';
      for (const [id, grp] of entries) {
        const meta = compMetaMap.get(id);
        const row = document.createElement('label');
        row.className = 'comp-item';
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = true;
        cb.addEventListener('change', () => {
          grp.visible = cb.checked;
          state.compVis.set(id, cb.checked);
          if (rtCtrl) rtCtrl.markDirty();
        });
        const nm = document.createElement('span');
        nm.textContent = (meta && meta.name) || grp.name || id;
        const kd = document.createElement('span');
        kd.className = 'comp-kind';
        kd.textContent = (meta && meta.kind) || '';
        row.append(cb, nm, kd);
        list.appendChild(row);
      }
      sec.appendChild(list);
    }
  }

  // 13. Export Section (Raster PNG, Ray-Traced PNG, Radiance HDR)
  {
    const sec = addSection('Export Image', false);
    let exportRes = 'viewport';
    let exportSpp = 256;
    let exportIncludeCb = true;

    addSelect(
      sec,
      'Resolution',
      [
        ['viewport', 'Viewport Size'],
        ['1080p', '1920 × 1080 (1080p)'],
        ['4k', '3840 × 2160 (4K)'],
      ],
      exportRes,
      (v) => (exportRes = v)
    );
    addSelect(
      sec,
      'RT Samples',
      [
        ['64', '64 spp (Fast)'],
        ['128', '128 spp'],
        ['256', '256 spp (High)'],
        ['512', '512 spp (Production)'],
      ],
      String(exportSpp),
      (v) => (exportSpp = parseInt(v, 10))
    );
    addCheckbox(sec, 'Include Colorbar Legend', exportIncludeCb, (v) => (exportIncludeCb = v));

    const getExportDims = () => {
      if (exportRes === '1080p') return [1920, 1080];
      if (exportRes === '4k') return [3840, 2160];
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      return [
        Math.max(320, Math.round(dom.viewport.clientWidth * dpr)),
        Math.max(240, Math.round(dom.viewport.clientHeight * dpr)),
      ];
    };

    const getPrimaryColorbarInfo = () => {
      const cb = state.colorbars[0];
      if (!cb) return null;
      return {
        label: cb.label,
        unit: cb.unit,
        min: cb.min,
        max: cb.max,
        formatVal: fmtNum,
        evalRgb: (t) => evalColormapSrgb(cb.cmap, t, [0, 0, 0]),
      };
    };

    const btnRow1 = document.createElement('div');
    btnRow1.className = 'btn-row';
    const btnRasterPng = document.createElement('button');
    btnRasterPng.className = 'btn-action';
    btnRasterPng.textContent = 'Export Raster PNG';
    btnRasterPng.addEventListener('click', async () => {
      renderer.render(scene, camera);
      const w = dom.rasterCanvas.width;
      const h = dom.rasterCanvas.height;
      const outC = document.createElement('canvas');
      outC.width = w;
      outC.height = h;
      const ctx = outC.getContext('2d');
      ctx.drawImage(dom.rasterCanvas, 0, 0, w, h);
      if (exportIncludeCb && window.__OMP_RT && window.__OMP_RT.compositeColorbarLegend) {
        window.__OMP_RT.compositeColorbarLegend(ctx, w, h, getPrimaryColorbarInfo(), state.theme === 'light');
      }
      outC.toBlob((blob) => {
        if (blob) downloadBlob(blob, `${(manifest.title || 'omp3d').replace(/\s+/g, '_')}_raster.png`);
      }, 'image/png');
    });
    btnRow1.appendChild(btnRasterPng);
    sec.appendChild(btnRow1);

    if (rtCtrl) {
      const btnRow2 = document.createElement('div');
      btnRow2.className = 'btn-row';

      let activeAbort = null;
      const runExportModal = async (title, fn) => {
        activeAbort = new AbortController();
        dom.exportTitle.textContent = title;
        dom.exportMsg.textContent = 'Preparing MuTracer render…';
        dom.exportBarFill.style.width = '0%';
        dom.exportOverlay.classList.add('visible');
        dom.exportCancel.onclick = () => {
          if (activeAbort) activeAbort.abort();
        };
        try {
          await fn(activeAbort.signal, (ev) => {
            if (!ev) return;
            const pct = ev.targetSamples > 0 ? Math.min(100, (ev.samples / ev.targetSamples) * 100) : 0;
            dom.exportBarFill.style.width = `${pct.toFixed(1)}%`;
            dom.exportMsg.textContent = `${ev.stage || 'tracing'} · ${ev.samples || 0} / ${ev.targetSamples || exportSpp} spp`;
          });
        } catch (err) {
          if (!activeAbort.signal.aborted) {
            alert(`Export failed: ${err && err.message ? err.message : err}`);
          }
        } finally {
          dom.exportOverlay.classList.remove('visible');
          activeAbort = null;
        }
      };

      const btnRtPng = document.createElement('button');
      btnRtPng.className = 'btn-action primary';
      btnRtPng.textContent = 'Ray-Traced PNG';
      btnRtPng.addEventListener('click', () => {
        const [w, h] = getExportDims();
        runExportModal(`Ray-Traced PNG (${w}×${h})`, async (signal, onProgress) => {
          const blob = await rtCtrl.exportPng({
            width: w,
            height: h,
            samples: exportSpp,
            includeColorbar: exportIncludeCb,
            colorbarInfo: getPrimaryColorbarInfo(),
            onProgress,
            signal,
          });
          downloadBlob(blob, `${(manifest.title || 'omp3d').replace(/\s+/g, '_')}_rt_${w}x${h}.png`);
        });
      });

      const btnHdr = document.createElement('button');
      btnHdr.className = 'btn-action';
      btnHdr.textContent = 'Export HDR (.hdr)';
      btnHdr.addEventListener('click', () => {
        const [w, h] = getExportDims();
        runExportModal(`Radiance HDR (${w}×${h})`, async (signal, onProgress) => {
          const blob = await rtCtrl.exportHdr({
            width: w,
            height: h,
            samples: exportSpp,
            onProgress,
            signal,
          });
          downloadBlob(blob, `${(manifest.title || 'omp3d').replace(/\s+/g, '_')}_${w}x${h}.hdr`);
        });
      });

      btnRow2.append(btnRtPng, btnHdr);
      sec.appendChild(btnRow2);
    }
  }

  // ── Top Toolbar & Playback Bar Wiring ───────────────────────────────────
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => setCameraPreset(btn.getAttribute('data-cam')));
  });

  document.getElementById('btn-mode-raster').addEventListener('click', () => {
    if (rtCtrl) rtCtrl.setActive(false);
  });
  document.getElementById('btn-mode-rt').addEventListener('click', async () => {
    if (rtCtrl) {
      await rtCtrl.setActive(true);
      updateGlyphs(state.frameIdx);
    }
  });

  const btnWire = document.getElementById('btn-wireframe');
  btnWire.addEventListener('click', () => {
    state.wireframe = !state.wireframe;
    btnWire.classList.toggle('active', state.wireframe);
    for (const w of feWireframes) w.visible = state.wireframe;
    if (state.wireframe) applyFrame(true);
  });

  document.getElementById('btn-theme').addEventListener('click', () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', state.theme);
    scene.background = getThemeBgColor();
    if (rtCtrl) rtCtrl.onThemeChange();
  });

  const btnSidebar = document.getElementById('btn-sidebar');
  btnSidebar.addEventListener('click', () => {
    const collapsed = dom.sidebar.classList.toggle('collapsed');
    btnSidebar.classList.toggle('active', !collapsed);
    handleResize();
  });

  // Playback bar
  const pbPlay = document.getElementById('pb-play');
  const pbPrev = document.getElementById('pb-prev');
  const pbNext = document.getElementById('pb-next');
  const pbScrubber = document.getElementById('pb-scrubber');
  const pbSpeed = document.getElementById('pb-speed');
  const pbLoop = document.getElementById('pb-loop');
  const pbReadout = document.getElementById('pb-readout');

  if (state.nFrames > 1) {
    dom.bottombar.hidden = false;
    pbScrubber.max = String(state.nFrames - 1);
  }

  function updatePlaybackReadout() {
    if (state.nFrames <= 1) return;
    pbScrubber.value = String(state.frameIdx);
    const tl = manifest.timeline || {};
    const vals = tl.values || [];
    const curVal = vals[state.frameIdx];
    const lbl = tl.label || 't';
    const unit = tl.unit || 's';
    if (curVal !== undefined) {
      pbReadout.textContent = `${lbl} = ${fmtNum(curVal)} ${unit} (${state.frameIdx + 1}/${state.nFrames})`;
    } else {
      pbReadout.textContent = `Frame ${state.frameIdx + 1} / ${state.nFrames}`;
    }
    pbPlay.textContent = state.playing ? '❚❚' : '▶';
    pbPlay.classList.toggle('playing', state.playing);
  }

  pbPlay.addEventListener('click', () => {
    state.playing = !state.playing;
    updatePlaybackReadout();
  });
  pbPrev.addEventListener('click', () => {
    state.playing = false;
    state.frameFloat = Math.max(0, state.frameIdx - 1);
    applyFrame(true);
  });
  pbNext.addEventListener('click', () => {
    state.playing = false;
    state.frameFloat = Math.min(state.nFrames - 1, state.frameIdx + 1);
    applyFrame(true);
  });
  pbScrubber.addEventListener('input', () => {
    state.playing = false;
    state.frameFloat = parseInt(pbScrubber.value, 10);
    applyFrame(true);
  });
  pbSpeed.addEventListener('change', () => {
    state.speed = parseFloat(pbSpeed.value) || 1;
  });
  pbLoop.addEventListener('change', () => {
    state.loop = pbLoop.checked;
  });

  window.addEventListener('keydown', (ev) => {
    if (ev.target && /INPUT|SELECT|TEXTAREA/.test(ev.target.tagName)) return;
    if (ev.code === 'Space' && state.nFrames > 1) {
      ev.preventDefault();
      state.playing = !state.playing;
      updatePlaybackReadout();
    } else if (ev.key === 'r' || ev.key === 'R') {
      setCameraPreset('iso');
    }
  });

  // ── Resize & Main Animation Loop ────────────────────────────────────────
  function handleResize() {
    const w = Math.max(1, dom.viewport.clientWidth);
    const h = Math.max(1, dom.viewport.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    if (rtCtrl) rtCtrl.resize();
  }
  const ro = new ResizeObserver(handleResize);
  ro.observe(dom.viewport);
  handleResize();

  // Initial scene population
  applyFrame(true);

  // Auto-launch MuTracer when config.mode === "raytraced"
  if (config && config.mode === 'raytraced' && rtCtrl) {
    rtCtrl.setActive(true);
  }

  let prevTime = performance.now();
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.1, (now - prevTime) * 0.001);
    prevTime = now;

    controls.update();

    let needsUpdate = false;
    if (state.playing && state.nFrames > 1) {
      state.frameFloat += dt * 24 * state.speed;
      if (state.frameFloat >= state.nFrames - 1) {
        if (state.loop) state.frameFloat = state.frameFloat % Math.max(1, state.nFrames - 1);
        else {
          state.frameFloat = state.nFrames - 1;
          state.playing = false;
        }
      }
      needsUpdate = true;
    }

    const phaseRunning =
      (manifest.modes && manifest.modes.length && state.modeAnimate) ||
      (manifest.harmonics && manifest.harmonics.freqs && manifest.harmonics.freqs.length && state.harmAnimate) ||
      (wbmItems.length && state.wbmAnimate) ||
      (mag3dItems.length && state.mag3dHarmonicAnim) ||
      (mag2dItems.length && state.mag2dHarmonicAnim);

    if (phaseRunning) {
      state.phase = (state.phase + dt * Math.PI * 2 * 0.55) % (Math.PI * 2);
      needsUpdate = true;
    }

    if (needsUpdate) applyFrame(false);

    if (rtCtrl && rtCtrl.state.active) {
      rtCtrl.tick();
    } else {
      renderer.render(scene, camera);
    }

    drawOrientationGizmo();
    updateMarkerLabels();
  }
  requestAnimationFrame(animate);
}

// ═══════════════════════════════════════════════════════════════════════════
// 6. Compact Raw WebGL2 Offline Fallback Renderer (Zero CDN Dependencies)
// ═══════════════════════════════════════════════════════════════════════════

function startOfflineWebGl2Fallback(config, manifest, bin, dom, errMsg) {
  dom.offlineBanner.textContent =
    `Offline Fallback Active (${errMsg || 'CDN unavailable'}): showing built-in raw WebGL2 geometry renderer.`;
  dom.offlineBanner.classList.add('visible');
  document.getElementById('renderer-toggle').style.display = 'none';
  dom.sidebar.classList.add('collapsed');

  const gl = dom.rasterCanvas.getContext('webgl2', { antialias: true });
  if (!gl) {
    dom.offlineBanner.textContent = 'WebGL2 is unavailable in this browser.';
    return;
  }

  const vsSrc = `#version 300 es
    in vec3 aPos;
    in vec3 aCol;
    uniform mat4 uMvp;
    uniform mat4 uModel;
    out vec3 vPos;
    out vec3 vCol;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vPos = wp.xyz;
      vCol = aCol;
      gl_Position = uMvp * wp;
    }`;

  const fsSrc = `#version 300 es
    precision highp float;
    in vec3 vPos;
    in vec3 vCol;
    out vec4 oCol;
    void main() {
      vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
      vec3 l1 = normalize(vec3(0.6, 0.9, 0.7));
      vec3 l2 = normalize(vec3(-0.7, 0.3, -0.5));
      float diff = 0.25 + 0.65 * abs(dot(n, l1)) + 0.20 * abs(dot(n, l2));
      oCol = vec4(vCol * diff, 1.0);
    }`;

  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const uMvp = gl.getUniformLocation(prog, 'uMvp');
  const uModel = gl.getUniformLocation(prog, 'uModel');
  const aPos = gl.getAttribLocation(prog, 'aPos');
  const aCol = gl.getAttribLocation(prog, 'aCol');

  // Helper to build a unit box mesh for fallback rigid primitives
  function makeBoxTris(sx, sy, sz) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const v = [
      [-hx,-hy,-hz],[hx,-hy,-hz],[hx,hy,-hz],[-hx,hy,-hz],
      [-hx,-hy,hz],[hx,-hy,hz],[hx,hy,hz],[-hx,hy,hz],
    ];
    const faces = [
      [0,2,1],[0,3,2],[4,5,6],[4,6,7],
      [0,1,5],[0,5,4],[2,3,7],[2,7,6],
      [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ];
    const out = new Float32Array(faces.length * 9);
    let p = 0;
    for (const [a, b, c] of faces) {
      out[p++] = v[a][0]; out[p++] = v[a][1]; out[p++] = v[a][2];
      out[p++] = v[b][0]; out[p++] = v[b][1]; out[p++] = v[b][2];
      out[p++] = v[c][0]; out[p++] = v[c][1]; out[p++] = v[c][2];
    }
    return out;
  }

  const drawables = [];
  const pushDrawable = (posArr, colArr, poses) => {
    if (!posArr || posArr.length < 9) return;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const pb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pb);
    gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    const cb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cb);
    gl.bufferData(gl.ARRAY_BUFFER, colArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(aCol);
    gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);
    drawables.push({ vao, count: Math.floor(posArr.length / 3), poses });
  };

  for (const b of manifest.bodies || []) {
    const g = b.geom || {};
    let posArr = null;
    if (g.type === 'trisurf') {
      const p = bin.read(g.pos || g.verts);
      const idx = bin.read(g.idx || g.tris);
      if (p && idx) {
        posArr = new Float32Array(idx.length * 3);
        for (let i = 0; i < idx.length; i++) {
          const vi = idx[i] * 3;
          posArr[i * 3] = p[vi]; posArr[i * 3 + 1] = p[vi + 1]; posArr[i * 3 + 2] = p[vi + 2];
        }
      }
    } else if (g.type === 'box') {
      const s = g.size || (g.half ? [g.half[0] * 2, g.half[1] * 2, g.half[2] * 2] : [1, 1, 1]);
      posArr = makeBoxTris(s[0], s[1], s[2]);
    } else {
      const r = g.r || g.radius || 0.3;
      posArr = makeBoxTris(r * 2, r * 2, (g.length || g.h || r * 2));
    }
    if (!posArr) continue;
    const c = b.color || [0.65, 0.72, 0.82];
    const colArr = new Float32Array(posArr.length);
    for (let i = 0; i < posArr.length; i += 3) {
      colArr[i] = c[0]; colArr[i + 1] = c[1]; colArr[i + 2] = c[2];
    }
    pushDrawable(posArr, colArr, bin.read(b.poses));
  }

  for (const fe of manifest.feMeshes || []) {
    const p = bin.read(fe.refPos);
    const tris = bin.read(fe.tris);
    if (!p || !tris) continue;
    const sc = fe.scalars && fe.scalars[0] ? bin.readFrame(fe.scalars[0].values, 0, Math.floor(p.length / 3)) : null;
    const [lo, hi] = sc ? computeMinMax(sc, !!fe.scalars[0].signed) : [0, 1];
    const inv = 1 / Math.max(1e-12, hi - lo);
    const posArr = new Float32Array(tris.length * 3);
    const colArr = new Float32Array(tris.length * 3);
    const rgb = [0, 0, 0];
    for (let i = 0; i < tris.length; i++) {
      const vi = tris[i];
      posArr[i * 3] = p[vi * 3]; posArr[i * 3 + 1] = p[vi * 3 + 1]; posArr[i * 3 + 2] = p[vi * 3 + 2];
      if (sc && vi < sc.length) {
        evalColormapSrgb((config && config.colormap) || 'viridis', (sc[vi] - lo) * inv, rgb);
        colArr[i * 3] = rgb[0]; colArr[i * 3 + 1] = rgb[1]; colArr[i * 3 + 2] = rgb[2];
      } else {
        colArr[i * 3] = 0.65; colArr[i * 3 + 1] = 0.74; colArr[i * 3 + 2] = 0.85;
      }
    }
    pushDrawable(posArr, colArr, null);
  }

  const bMin = (manifest.bounds && manifest.bounds.min) || [-1, -1, -1];
  const bMax = (manifest.bounds && manifest.bounds.max) || [1, 1, 1];
  const cx = 0.5 * (bMin[0] + bMax[0]);
  const cy = 0.5 * (bMin[1] + bMax[1]);
  const cz = 0.5 * (bMin[2] + bMax[2]);
  let dist = Math.max(0.5, Math.hypot(bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2]) * 1.5);
  let yaw = 0.8, pitch = 0.55;
  let dragging = false, lx = 0, ly = 0;

  dom.rasterCanvas.addEventListener('pointerdown', (e) => { dragging = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener('pointerup', () => { dragging = false; });
  window.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    yaw -= (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  });
  dom.rasterCanvas.addEventListener('wheel', (e) => {
    dist = Math.max(0.1, dist * (1 + e.deltaY * 0.001));
  }, { passive: true });

  // Minimal 4x4 column-major matrix utilities
  const mul4 = (a, b) => {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  };
  const persp = (fov, asp, n, f) => {
    const t = 1 / Math.tan(fov * 0.5);
    const o = new Float32Array(16);
    o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = (2 * f * n) / (n - f);
    return o;
  };
  const lookAt = (ex, ey, ez, tx, ty, tz, ux, uy, uz) => {
    let zx = ex - tx, zy = ey - ty, zz = ez - tz;
    let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
    let xx = uy * zz - uz * zy, xy = uz * zx - ux * zz, xz = ux * zy - uy * zx;
    let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * ex + xy * ey + xz * ez), -(yx * ex + yy * ey + yz * ez), -(zx * ex + zy * ey + zz * ez), 1,
    ]);
  };
  const quatPoseMat = (p, o) => {
    const px = p[o], py = p[o + 1], pz = p[o + 2];
    const w = p[o + 3], x = p[o + 4], y = p[o + 5], z = p[o + 6];
    return new Float32Array([
      1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y), 0,
      2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x), 0,
      2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y), 0,
      px, py, pz, 1,
    ]);
  };
  const idMat = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

  function draw() {
    requestAnimationFrame(draw);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(dom.viewport.clientWidth * dpr));
    const h = Math.max(1, Math.floor(dom.viewport.clientHeight * dpr));
    if (dom.rasterCanvas.width !== w || dom.rasterCanvas.height !== h) {
      dom.rasterCanvas.width = w;
      dom.rasterCanvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.106, 0.106, 0.106, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const ex = cx + dist * Math.cos(pitch) * Math.cos(yaw);
    const ey = cy + dist * Math.cos(pitch) * Math.sin(yaw);
    const ez = cz + dist * Math.sin(pitch);
    const vp = mul4(persp(0.7, w / h, dist * 0.005, dist * 40), lookAt(ex, ey, ez, cx, cy, cz, 0, 0, 1));
    gl.uniformMatrix4fv(uMvp, false, vp);

    for (const d of drawables) {
      const m = d.poses && d.poses.length >= 7 ? quatPoseMat(d.poses, 0) : idMat;
      gl.uniformMatrix4fv(uModel, false, m);
      gl.bindVertexArray(d.vao);
      gl.drawArrays(gl.TRIANGLES, 0, d.count);
    }
  }
  requestAnimationFrame(draw);
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. Boot Entry Point
// ═══════════════════════════════════════════════════════════════════════════

async function loadThreeModules() {
  try {
    const [THREE, ocMod, envMod] = await Promise.all([
      import('three'),
      import('three/addons/controls/OrbitControls.js'),
      import('three/addons/environments/RoomEnvironment.js'),
    ]);
    return {
      THREE,
      OrbitControls: ocMod.OrbitControls,
      RoomEnvironment: envMod.RoomEnvironment,
    };
  } catch (_) {
    // Secondary fallback to esm.sh which rewrites bare 'three' imports cleanly even without importmap
    const [THREE, ocMod, envMod] = await Promise.all([
      import('https://esm.sh/three@0.175.0'),
      import('https://esm.sh/three@0.175.0/examples/jsm/controls/OrbitControls.js'),
      import('https://esm.sh/three@0.175.0/examples/jsm/environments/RoomEnvironment.js'),
    ]);
    return {
      THREE,
      OrbitControls: ocMod.OrbitControls,
      RoomEnvironment: envMod.RoomEnvironment,
    };
  }
}

async function boot() {
  const config = readJsonScript('omp-config', { mode: 'interactive', defaultTheme: 'dark' });
  const manifest = readJsonScript('omp-manifest', { version: 1, title: 'OpenMultiPhysics 3D', bounds: { min: [-1, -1, -1], max: [1, 1, 1], size: [2, 2, 2] } });
  const dom = ensureDomShell(config, manifest);

  let bin;
  try {
    const buf = await decodeBinaryPayload();
    bin = new BinStore(buf);
  } catch (err) {
    dom.offlineBanner.textContent = `Binary decode error: ${err && err.message ? err.message : err}`;
    dom.offlineBanner.classList.add('visible');
    return;
  }

  let mods;
  try {
    mods = await loadThreeModules();
  } catch (err) {
    console.warn('[OMP3D] Three.js load failed; starting offline WebGL2 fallback:', err);
    startOfflineWebGl2Fallback(config, manifest, bin, dom, err && err.message ? err.message : 'offline');
    return;
  }

  try {
    await startThreeViewer(
      mods.THREE,
      mods.OrbitControls,
      mods.RoomEnvironment,
      config,
      manifest,
      bin,
      dom
    );
  } catch (err) {
    console.error('[OMP3D] Three.js viewer initialization failed:', err);
    dom.offlineBanner.textContent = `3D viewer error: ${err && err.message ? err.message : err}`;
    dom.offlineBanner.classList.add('visible');
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
