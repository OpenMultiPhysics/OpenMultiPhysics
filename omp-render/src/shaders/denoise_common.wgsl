// Real-time denoiser: a temporal exponential moving average with reverse reprojection (Nehab, Sander, Lawrence, Tatarchuk
// & Isidoro 2007) followed by the edge-avoiding a-trous wavelet filter (Dammertz, Sewtz, Hanika & Lensch 2010) with
// intra-frame spatial variance-guided color stopping (Rousselle, Manzi & Zwicker 2013), normal and position edge-stopping
// weights. Shared declarations of the three kernels in denoise_temporal.wgsl, denoise_atrous.wgsl and denoise_final.wgsl.
//
// The shading S is filtered, never the albedo: S = L / albedo per channel, or for a data-faithful colormapped surface the
// scalar lum(L) / lum(albedo) (L = albedo * S exactly there), so the legend colors and their band edges stay exact and a field
// value that changes between playback frames does not ghost.
//
// G-buffer of the path tracer (4 vec4 per pixel): [0] position (render space), field value; [1] shading normal, id (-1: no
// surface); [2] albedo, 1 when the shading is the scalar S (-1 for smooth refractive/transmissive); [3] foreground radiance, background weight.

struct Cam {
    o: vec4<f32>,
    f: vec4<f32>,
    r: vec4<f32>,
    u: vec4<f32>,
    c: vec4<f32>,       // view axis in the image [px] (x, y), focal length [px] or px per render unit (z), 1 when orthographic (w)
}

struct Params {
    dims: vec4<u32>,    // width, height, samples of the frame, flags
    cfg: vec4<f32>,     // x: smallest history weight, y: history cap [frames], z: exposure factor 2^EV (cinematic), w: frames in the refine mean
    prm: vec4<u32>,     // x: a-trous iteration
    cur: Cam,
    prev: Cam,
}

const FL_RESET: u32 = 1u;       // no usable history
const FL_STATIC: u32 = 2u;      // same camera and scene as the last frame: history is read at the same pixel
const FL_CINEMATIC: u32 = 4u;   // AgX view transform (else identity and the sRGB encoding)
const FL_DENOISE: u32 = 8u;     // spatial filter (else the temporally accumulated shading is shown)
const FL_REFINE: u32 = 16u;     // running mean of the displayed frames (jittered frames of a static view)
const FL_EDGE_BYPASS: u32 = 32u; // with several samples per frame, edge pixels show the mean of the samples
const FL_RAW: u32 = 64u;        // no demodulation (media): the radiance of the frame is shown
const FL_PHYSICAL: u32 = 128u;  // ISO 12232:2019 physical camera exposure (bypasses AgX)
const FL_SENSOR_NOISE: u32 = 256u; // optional shot + read noise in physical sensor mode

@group(0) @binding(0) var<uniform> pa: Params;

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn flag(f: u32) -> bool {
    return (pa.dims.w & f) != 0u;
}

// Floor for per-channel albedo demodulation on non-colormapped surfaces: bounds specular/indirect noise amplification on dark or
// saturated materials while keeping `remod(demod(l, alb, 0.0), alb, 0.0) == l` exact (including pure-black glossy surfaces).
const DEMOD_FLOOR: f32 = 0.04;

fn demod(l: vec3<f32>, alb: vec3<f32>, scalar: f32) -> vec3<f32> {
    if (scalar > 0.5) {
        return vec3<f32>(lum(l) / max(lum(alb), 1.0e-3));
    }
    return l / max(alb, vec3<f32>(DEMOD_FLOOR));
}

fn remod(s: vec3<f32>, alb: vec3<f32>, scalar: f32) -> vec3<f32> {
    if (scalar > 0.5) {
        return alb * s.x;
    }
    return max(alb, vec3<f32>(DEMOD_FLOOR)) * s;
}

fn depth_of(cam: Cam, p: vec3<f32>) -> f32 {
    return dot(p - cam.o.xyz, cam.f.xyz);
}

// Edge length of a pixel at the depth z, in render units.
fn footprint(cam: Cam, z: f32) -> f32 {
    if (cam.c.w > 0.5) {
        return 1.0 / cam.c.z;
    }
    return max(z, 1.0e-9) / cam.c.z;
}

// Continuous pixel position (pixel k covers [k, k + 1)) and depth of the world point p seen from cam.
fn project(cam: Cam, p: vec3<f32>) -> vec3<f32> {
    let v = p - cam.o.xyz;
    let z = dot(v, cam.f.xyz);
    let x = dot(v, cam.r.xyz);
    let y = dot(v, cam.u.xyz);
    if (cam.c.w > 0.5) {
        return vec3<f32>(cam.c.x + x * cam.c.z, cam.c.y - y * cam.c.z, z);
    }
    let zz = max(z, 1.0e-9);
    return vec3<f32>(cam.c.x + x / zz * cam.c.z, cam.c.y - y / zz * cam.c.z, z);
}
