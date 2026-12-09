// Path tracer, tier T1. Shared declarations: constants, uniforms, bindings, RNG and
// small helpers. The files pt_common, pt_geom, pt_surface, pt_bsdf, pt_light and pt_main are concatenated in this order
// (render/pt.rs); there is no cross-file import in WGSL.
//
// Bindings (8 storage buffers, the default limit, and two uniforms):
//   0 Frame (uniform)          per-render constants (camera, lights, offsets)
//   1 TileP (uniform, dynamic) tile rectangle and sample index of one dispatch
//   2 accum (rw)               per pixel: rgb sum of the samples, w = number of samples whose camera ray hit geometry
//   3 counters (rw, atomic)    0 rays traced, 1 samples, 2 NaN / Inf samples, 3 data-faithful shading clipped
//   4 nodes                    BVH nodes of the three primitive kinds (triangles, spheres, capsules), 32 bytes each
//   5 tris                     triangles in leaf order (48 bytes: v0 i0 v1 i1 v2 i2, i0 = original triangle index)
//   6 vattr                    4 vec4<u32> per original triangle: three corners (normal xyz, field value) and
//                              (rgba0, rgba1, rgba2, meta)
//   7 prims                    spheres and capsules, 3 vec4<f32> each
//   8 data (f32)               materials, colormap LUT, compensation tables, environment map and its CDFs
//   9 rayio (rw)               rays in / hits out of trace_main (the BVH checks); live renders: 3 vec4 per pixel, the G-buffer of the first hit
//                              (position + field value; normal + id, -1 for a miss; albedo + scalar-shading flag)
//  11..13                      the volume (vol_track.wgsl)
//  14 tex_layers               texture layers of the materials (RGBA8 2D array, one white layer without textures)
//  15 tex_samp                 their sampler (bilinear, repeat)

const PI: f32 = 3.14159265358979;
const INV_PI: f32 = 0.318309886183791;
const BIG: f32 = 3.0e38;
const NONE: u32 = 0xffffffffu;
const STACK_N: u32 = 32u;
const TABLE_N: u32 = 32u;

const FLAG_DATA_FAITHFUL: u32 = 1u;
const FLAG_FLAT: u32 = 2u;
const FLAG_NO_JITTER: u32 = 4u;
const FLAG_NO_COMP: u32 = 8u;
const FLAG_TRANSPARENT: u32 = 16u;
// live renders: the first sample of a frame (TileP.smp.y == 1) also writes the G-buffer of the first hit to `rayio`; shadows and ambient
// occlusion can be dropped (the light is then not tested for occlusion)
const FLAG_LIVE: u32 = 32u;
const FLAG_NO_SHADOW: u32 = 64u;
const FLAG_NO_AO: u32 = 128u;

const KIND_TRI: u32 = 0u;
const KIND_SPHERE: u32 = 1u;
const KIND_CAPSULE: u32 = 2u;
// the ground plane under the scene (pt_main.wgsl: intersect_all), not in the acceleration structures
const KIND_GROUND: u32 = 3u;

const MAT_STRIDE: u32 = 24u;
const TEX_REC: u32 = 16u;

struct Frame {
    cam_o: vec4<f32>,    // xyz eye (render space)
    cam_f: vec4<f32>,    // forward
    cam_r: vec4<f32>,    // right
    cam_u: vec4<f32>,    // up
    cam_c: vec4<f32>,    // x, y: view axis in the image [px]; z: focal length [px] (perspective) or px per render unit (orthographic); w: 1 orthographic
    sun_dir: vec4<f32>,  // xyz: direction to the sun; w: h = 1 - cos(angular radius), 0 for a delta light
    sun_rad: vec4<f32>,  // rgb: radiance of the disc (irradiance for a delta light); w: 1 when there is a sun
    env: vec4<f32>,      // rgb: uniform radiance; w: 0 uniform, 1 equirectangular map
    light: vec4<f32>,    // x: P_sun, y: P_env (light selection), z: exposure k_exp, w: S_max
    img: vec4<u32>,      // width, height
    cfg: vec4<u32>,      // max depth, flags, seed, Russian roulette start depth
    roots: vec4<u32>,    // root node of the triangle, sphere and capsule BVH (NONE: absent), sphere prims base
    roots2: vec4<u32>,   // capsule prims base, ...
    offs0: vec4<u32>,    // data offsets: materials, colormap, E1, E_d
    offs1: vec4<u32>,    // data offsets: Ebar_d, env marginal CDF, env conditional CDFs, env texels
    env_dims: vec4<u32>, // env map width, height
    stage: vec4<f32>,    // x: ground (0 none, 1 plane, 2 shadow catcher), y: ground height (render space), z: ground albedo, w: E_ground
    stage2: vec4<f32>,   // x: render-space radius [m per render unit], y: 1 when camera rays that miss show the environment,
                         // z: factor on the environment map's radiance, w: rotation of the map about +z [rad]
    texp: vec4<u32>,     // x: offset of the texture records in data (NONE: none), y: texture layers
}

struct TileP {
    rect: vec4<u32>,     // x0, y0, width, height
    smp: vec4<u32>,      // sample index, first ray, ray count, total rays
}

struct BvhNode {
    bmin: vec3<f32>,
    a: u32,
    bmax: vec3<f32>,
    b: u32,
}

struct Tri {
    v0: vec3<f32>,
    i0: u32,
    v1: vec3<f32>,
    i1: u32,
    v2: vec3<f32>,
    i2: u32,
}

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> T: TileP;
@group(0) @binding(2) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> tris: array<Tri>;
@group(0) @binding(6) var<storage, read> vattr: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> prims: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> data: array<f32>;
@group(0) @binding(9) var<storage, read_write> rayio: array<vec4<f32>>;
@group(0) @binding(14) var tex_layers: texture_2d_array<f32>;
@group(0) @binding(15) var tex_samp: sampler;

// ---------------------------------------------------------------------------------------------------- RNG

// PCG4D hash (Jarzynski & Olano 2020).
fn pcg4d(v_in: vec4<u32>) -> vec4<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v = v ^ (v >> vec4<u32>(16u));
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

// Uniform in [0, 1 - 2^-24].
fn u01(x: u32) -> f32 {
    return f32(x >> 8u) * 5.9604645e-8;
}

// Four uniforms of one pixel, sample and dimension block; independent of tiling and dispatch order.
fn rand4(px: vec2<u32>, sample_index: u32, dim: u32, seed: u32) -> vec4<f32> {
    let h = pcg4d(vec4<u32>(px.x, px.y, sample_index, dim ^ (seed * 0x9E3779B9u)));
    return vec4<f32>(u01(h.x), u01(h.y), u01(h.z), u01(h.w));
}

// ---------------------------------------------------------------------------------------------------- helpers

fn lum(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn max3(c: vec3<f32>) -> f32 {
    return max(max(c.x, c.y), c.z);
}

fn is_bad(x: f32) -> bool {
    // fast math (Metal) may drop x != x: test the bits
    return (bitcast<u32>(x) & 0x7fffffffu) >= 0x7f800000u;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn unpack_rgba(p: u32) -> vec4<f32> {
    return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32(p >> 24u)) / 255.0;
}

fn dat4(i: u32) -> vec4<f32> {
    return vec4<f32>(data[i], data[i + 1u], data[i + 2u], data[i + 3u]);
}

struct Basis {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
}

// Orthonormal basis about n (Duff et al. 2017).
fn make_basis(n: vec3<f32>) -> Basis {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    var o: Basis;
    o.t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    o.b = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    o.n = n;
    return o;
}

fn to_local(bs: Basis, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, bs.t), dot(v, bs.b), dot(v, bs.n));
}

fn to_world(bs: Basis, v: vec3<f32>) -> vec3<f32> {
    return v.x * bs.t + v.y * bs.b + v.z * bs.n;
}

// Cosine-weighted hemisphere (Malley), density cos / pi.
fn cosine_hemisphere(u: vec2<f32>) -> vec3<f32> {
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u.x, 0.0)));
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    // q = (w, x, y, z)
    let qv = q.yzw;
    let t = 2.0 * cross(qv, v);
    return v + q.x * t + cross(qv, t);
}
