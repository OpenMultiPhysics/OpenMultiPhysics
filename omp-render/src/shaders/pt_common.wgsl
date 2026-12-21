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
//   9 rayio (rw)               rays in / hits out of trace_main (the BVH checks); live renders: 4 vec4 per pixel, the G-buffer of the primary hit
//                              (position + field value; normal + id, -1 for a miss; albedo + scalar-shading flag; foreground radiance + background weight)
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
const FLAG_TRANSMISSIVE: u32 = 256u;
const FLAG_SPECTRAL: u32 = 512u;

const KIND_TRI: u32 = 0u;
const KIND_SPHERE: u32 = 1u;
const KIND_CAPSULE: u32 = 2u;
// the ground plane under the scene (pt_main.wgsl: intersect_all), not in the acceleration structures
const KIND_GROUND: u32 = 3u;

const MAT_STRIDE: u32 = 32u;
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

// ---------------------------------------------------------------------------------------------------- RNG / QMC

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

// Bit-reversed 4D Sobol direction vectors for dimensions 1, 2, 3 (Joe & Kuo 2008 `new-joe-kuo-6.21201`);
// dimension 0 is the Van der Corput sequence whose bit-reversed direction matrix is the identity.
var<private> SOBOL_REV: array<vec3<u32>, 32> = array<vec3<u32>, 32>(
    vec3<u32>(0x00000001u, 0x00000001u, 0x00000001u),
    vec3<u32>(0x00000003u, 0x00000003u, 0x00000003u),
    vec3<u32>(0x00000005u, 0x00000006u, 0x00000004u),
    vec3<u32>(0x0000000fu, 0x00000009u, 0x0000000au),
    vec3<u32>(0x00000011u, 0x00000017u, 0x0000001fu),
    vec3<u32>(0x00000033u, 0x0000003au, 0x0000002eu),
    vec3<u32>(0x00000055u, 0x00000071u, 0x00000045u),
    vec3<u32>(0x000000ffu, 0x000000a3u, 0x000000c9u),
    vec3<u32>(0x00000101u, 0x00000116u, 0x0000011bu),
    vec3<u32>(0x00000303u, 0x00000339u, 0x000002a4u),
    vec3<u32>(0x00000505u, 0x00000677u, 0x0000079au),
    vec3<u32>(0x00000f0fu, 0x000009aau, 0x00000b67u),
    vec3<u32>(0x00001111u, 0x00001601u, 0x0000101eu),
    vec3<u32>(0x00003333u, 0x00003903u, 0x0000302du),
    vec3<u32>(0x00005555u, 0x00007706u, 0x00004041u),
    vec3<u32>(0x0000ffffu, 0x0000aa09u, 0x0000a0c3u),
    vec3<u32>(0x00010001u, 0x00010117u, 0x0001f104u),
    vec3<u32>(0x00030003u, 0x0003033au, 0x0002e28au),
    vec3<u32>(0x00050005u, 0x00060671u, 0x000457dfu),
    vec3<u32>(0x000f000fu, 0x000909a3u, 0x000c9baeu),
    vec3<u32>(0x00110011u, 0x00171616u, 0x0011a105u),
    vec3<u32>(0x00330033u, 0x003a3939u, 0x002a7289u),
    vec3<u32>(0x00550055u, 0x00717777u, 0x0079e7dbu),
    vec3<u32>(0x00ff00ffu, 0x00a3aaaau, 0x00b6dba4u),
    vec3<u32>(0x01010101u, 0x01170001u, 0x0100011au),
    vec3<u32>(0x03030303u, 0x033a0003u, 0x030002a7u),
    vec3<u32>(0x05050505u, 0x06710006u, 0x0400079eu),
    vec3<u32>(0x0f0f0f0fu, 0x09a30009u, 0x0a000b6du),
    vec3<u32>(0x11111111u, 0x16160017u, 0x1f001001u),
    vec3<u32>(0x33333333u, 0x3939003au, 0x2e003003u),
    vec3<u32>(0x55555555u, 0x77770071u, 0x45004004u),
    vec3<u32>(0xffffffffu, 0xaaaa00a3u, 0xc900a00au),
);

// Laine-Karras base-2 nested permutation hash (Burley 2020, "Practical Hash-based Owen Scrambling", JCGT 9(4)).
fn laine_karras_u32(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return x;
}

fn laine_karras_vec4(x_in: vec4<u32>, seed: vec4<u32>) -> vec4<u32> {
    var x = x_in + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return x;
}

// Four stratified Owen-scrambled 4D Sobol uniforms of one pixel, sample and dimension block; independent of tiling and dispatch order.
fn rand4(px: vec2<u32>, sample_index: u32, dim: u32, seed: u32) -> vec4<f32> {
    let h = pcg4d(vec4<u32>(px.x, px.y, dim, seed));
    let shuf_seed = h.x ^ h.y ^ h.z ^ h.w;
    let idx = reverseBits(laine_karras_u32(reverseBits(sample_index), shuf_seed));
    var xr = vec4<u32>(idx, 0u, 0u, 0u);
    var tmp = idx;
    var bit = 0u;
    loop {
        if (tmp == 0u) {
            break;
        }
        if ((tmp & 1u) != 0u) {
            let v = SOBOL_REV[bit];
            xr = vec4<u32>(xr.x, xr.y ^ v.x, xr.z ^ v.y, xr.w ^ v.z);
        }
        tmp = tmp >> 1u;
        bit += 1u;
    }
    let scr = reverseBits(laine_karras_vec4(xr, h));
    return vec4<f32>(u01(scr.x), u01(scr.y), u01(scr.z), u01(scr.w));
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

// Exact unpolarized Fresnel reflectance of a dielectric interface (ci >= 0, eta = n_transmitted / n_incident).
fn fresnel_dielectric(ci: f32, eta: f32) -> f32 {
    let st2 = (1.0 - ci * ci) / (eta * eta);
    if (st2 >= 1.0) {
        return 1.0; // total internal reflection
    }
    let ct = sqrt(1.0 - st2);
    let rs = (ci - eta * ct) / (ci + eta * ct);
    let rp = (eta * ci - ct) / (eta * ci + ct);
    return 0.5 * (rs * rs + rp * rp);
}
