// Participating media: one scalar volume on a regular grid, with a transfer function to color and extinction, rendered by
// emission-absorption plus single scattering. Concatenated after pt_light and before pt_main.
//
// Bindings (render/volume.rs, VolumeBinding; binding 10 is the TLAS of tier T2):
//   11 vol_field  (texture_3d<f32>, r32float, textureLoad only) cell-center values, NaN = no data (solids, outside a mesh)
//   12 vol_major  (texture_3d<f32>, r32float) one majorant of sigma_t per brick of 8^3 cells [1 / render unit]; 0 = empty
//   13 V          (uniform) grid placement in render space, transfer table, flags; also the render-space radius [m per render unit]
//
// Estimators: delta (Woodcock) tracking, Woodcock et al. (1965). Free flights are sampled against the brick majorant
// through a 3D DDA over the bricks (Amanatides & Woo 1987), restarted at every brick boundary (exponential flights are
// memoryless). A tentative collision at x is real with probability sigma_t(x) / majorant; a ray that reaches the end of the
// segment without a real collision contributes transmittance 1, one that has a real collision 0 (binary estimator of
// T = exp(-int sigma_t), unbiased while the majorant bounds sigma_t in every brick). The first real collision also carries
// the emission, (1 - albedo) C(x) (collision estimator of int T sigma_a C dt), and, with probability albedo, the
// single-scatter event with next-event estimation.

struct VolU {
    lo: vec4<f32>,   // xyz: lower corner of the grid (render space); w: 1 when there is a volume
    h: vec4<f32>,    // xyz: cell size (render units)
    n: vec4<u32>,    // xyz: cells per axis; w: flags (VOL_FLAG_*)
    nb: vec4<u32>,   // xyz: bricks per axis; w: cells per brick edge
    tf: vec4<f32>,   // x: value at u = 0; y: 1 / value span; z: single-scattering albedo; w: Henyey-Greenstein g
    misc: vec4<f32>, // x: render-space radius [m per render unit]; y, z, w: unused
    lut: array<vec4<f32>, 256>, // rgb: emission color (linear, times the emission factor); a: sigma_t [1 / render unit]
}

@group(0) @binding(11) var vol_field: texture_3d<f32>;
@group(0) @binding(12) var vol_major: texture_3d<f32>;
@group(0) @binding(13) var<uniform> V: VolU;

const VOL_FLAG_ON: u32 = 1u;
const VOL_FLAG_SECONDARY: u32 = 2u;
// Bound on the tentative collisions of one walk (keeps a dispatch short in optically thick media; the walk then stops,
// which only matters beyond an optical depth of several hundred majorant units).
const VOL_MAX_COLLISIONS: u32 = 4096u;
const VOL_MAX_STEPS: u32 = 4096u;

fn vol_on() -> bool {
    return (V.n.w & VOL_FLAG_ON) != 0u;
}

fn vol_secondary() -> bool {
    return (V.n.w & VOL_FLAG_SECONDARY) != 0u;
}

fn vmin3(v: vec3<f32>) -> f32 {
    return min(min(v.x, v.y), v.z);
}

// ---------------------------------------------------------------------------------------------------- RNG for open loops

// Seed of a PCG32 stream for one pixel, sample and dimension block (loops of unknown length step a state).
fn vrng_seed(px: vec2<u32>, sidx: u32, dim: u32) -> u32 {
    return pcg4d(vec4<u32>(px.x, px.y, sidx, (dim ^ 0x5bd1e995u) ^ (F.cfg.z * 0x9E3779B9u))).x;
}

// PCG32 step with the RXS-M-XS output (O'Neill 2014); uniform in [0, 1 - 2^-24].
fn vrng_next(s: ptr<function, u32>) -> f32 {
    let st = *s;
    *s = st * 747796405u + 2891336453u;
    var w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    w = (w >> 22u) ^ w;
    return u01(w);
}

// ---------------------------------------------------------------------------------------------------- field and medium

// Trilinear interpolation of the cell-center values at p (render space): positions clamp to the outer cell centers, corners
// without data are dropped and the other weights renormalized (the CPU twin is VolumeGrid::sample). y = 0: no data.
fn vol_value(p: vec3<f32>) -> vec2<f32> {
    let nf = vec3<f32>(V.n.xyz);
    let c = clamp((p - V.lo.xyz) / V.h.xyz - vec3<f32>(0.5), vec3<f32>(0.0), nf - vec3<f32>(1.0));
    let nmax = vec3<i32>(V.n.xyz) - vec3<i32>(1);
    let i0 = min(vec3<i32>(floor(c)), max(nmax - vec3<i32>(1), vec3<i32>(0)));
    let f = c - vec3<f32>(i0);
    var acc = 0.0;
    var ws = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let ci = min(i0 + vec3<i32>(o), nmax);
        let v = textureLoad(vol_field, ci, 0).r;
        let wv = select(vec3<f32>(1.0) - f, f, o == vec3<u32>(1u));
        let w = wv.x * wv.y * wv.z;
        if (!is_bad(v)) {
            acc += w * v;
            ws += w;
        }
    }
    if (ws <= 1.0e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(acc / ws, 1.0);
}

// Transfer table at u (linear interpolation of the 256 entries, clamped).
fn vol_lut(u: f32) -> vec4<f32> {
    let x = clamp(u, 0.0, 1.0) * 255.0;
    let i = min(u32(floor(x)), 254u);
    let f = x - f32(i);
    return mix(V.lut[i], V.lut[i + 1u], f);
}

// rgb: emission color, a: sigma_t [1 / render unit] at p (0 without data).
fn vol_medium(p: vec3<f32>) -> vec4<f32> {
    let s = vol_value(p);
    if (s.y == 0.0) {
        return vec4<f32>(0.0);
    }
    return vol_lut((s.x - V.tf.x) * V.tf.y);
}

// Parametric interval [t0, t1] of the ray inside the grid box and before t_max (empty when t0 >= t1).
fn vol_box(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> vec2<f32> {
    let lo = V.lo.xyz;
    let hi = V.lo.xyz + V.h.xyz * vec3<f32>(V.n.xyz);
    let inv = safe_inv_dir(d);
    let ta = (lo - o) * inv;
    let tb = (hi - o) * inv;
    let t0 = max(max3(min(ta, tb)), 0.0);
    let t1 = min(vmin3(max(ta, tb)), t_max);
    return vec2<f32>(t0, t1);
}

// ---------------------------------------------------------------------------------------------------- brick DDA

struct Dda {
    cell: vec3<i32>,
    t_next: vec3<f32>,  // t of the next brick boundary per axis
    t_delta: vec3<f32>,
    step: vec3<i32>,
}

fn dda_init(o: vec3<f32>, d: vec3<f32>, t0: f32) -> Dda {
    var s: Dda;
    let bsize = V.h.xyz * f32(V.nb.w);
    let inv = safe_inv_dir(d);
    let pg = (o + t0 * d - V.lo.xyz) / bsize;
    s.cell = vec3<i32>(clamp(floor(pg), vec3<f32>(0.0), vec3<f32>(V.nb.xyz) - vec3<f32>(1.0)));
    let pos = d >= vec3<f32>(0.0);
    s.step = select(vec3<i32>(-1), vec3<i32>(1), pos);
    let first = V.lo.xyz + (vec3<f32>(s.cell) + select(vec3<f32>(0.0), vec3<f32>(1.0), pos)) * bsize;
    s.t_next = (first - o) * inv;
    s.t_delta = abs(bsize * inv);
    return s;
}

// Moves to the next brick; false when the ray leaves the grid.
fn dda_step(s: ptr<function, Dda>) -> bool {
    let tn = (*s).t_next;
    if (tn.x <= tn.y && tn.x <= tn.z) {
        (*s).cell.x += (*s).step.x;
        (*s).t_next.x += (*s).t_delta.x;
    } else if (tn.y <= tn.z) {
        (*s).cell.y += (*s).step.y;
        (*s).t_next.y += (*s).t_delta.y;
    } else {
        (*s).cell.z += (*s).step.z;
        (*s).t_next.z += (*s).t_delta.z;
    }
    let c = (*s).cell;
    return all(c >= vec3<i32>(0)) && all(c < vec3<i32>(V.nb.xyz));
}

// ---------------------------------------------------------------------------------------------------- estimators

// Delta-tracking transmittance along o + t d, t in [0, t_max]: 1 when the ray crosses the segment without a real collision,
// else 0, so the mean over samples is T (unbiased while the majorant bounds sigma_t in every brick).
fn vol_transmittance(o: vec3<f32>, d: vec3<f32>, t_max: f32, rng: ptr<function, u32>) -> f32 {
    if (!vol_on()) {
        return 1.0;
    }
    let tb = vol_box(o, d, t_max);
    if (tb.x >= tb.y) {
        return 1.0;
    }
    var dda = dda_init(o, d, tb.x);
    var t = tb.x;
    var coll = 0u;
    for (var it = 0u; it < VOL_MAX_STEPS; it++) {
        let t_exit = max(min(vmin3(dda.t_next), tb.y), t);
        let maj = textureLoad(vol_major, dda.cell, 0).r;
        if (maj > 0.0) {
            loop {
                t -= log(1.0 - vrng_next(rng)) / maj;
                if (t >= t_exit) {
                    break;
                }
                coll += 1u;
                if (vrng_next(rng) < min(vol_medium(o + t * d).a / maj, 1.0)) {
                    return 0.0; // a real collision
                }
                if (coll >= VOL_MAX_COLLISIONS) {
                    return 0.0;
                }
            }
        }
        t = t_exit;
        if (t >= tb.y || !dda_step(&dda)) {
            break;
        }
    }
    return 1.0;
}

// Henyey-Greenstein phase function for the angle between the propagation directions in and out: cos = dot(-wi, wo), with
// wo toward the viewer and wi toward the light (g > 0: forward scattering).
fn hg_phase(wo: vec3<f32>, wi: vec3<f32>, g: f32) -> f32 {
    let c = -dot(wo, wi);
    let den = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * den * sqrt(max(den, 1.0e-12)));
}

// Single-scattered radiance at p toward wo: next-event estimation of the sun and of the environment (uniform: the sphere
// sampled uniformly; map: its importance sampling), shadow rays tested against the geometry and delta-tracked through the
// volume. The path ends here (single scattering), so no MIS is needed.
fn vol_inscatter(p: vec3<f32>, wo: vec3<f32>, px: vec2<u32>, sidx: u32, depth: u32, rng: ptr<function, u32>, rays: ptr<function, u32>) -> vec3<f32> {
    var l = vec3<f32>(0.0);
    let g = V.tf.w;
    let u = rand4(px, sidx, 16u * depth + 12u, F.cfg.z);
    if (has_sun()) {
        let ls = sample_sun(u.xy);
        if (ls.pdf > 0.0) {
            *rays += 1u;
            if (!occluded(p, ls.wi, BIG)) {
                l += ls.le * (hg_phase(wo, ls.wi, g) * vol_transmittance(p, ls.wi, BIG, rng) / ls.pdf);
            }
        }
    }
    if (has_env()) {
        var wi: vec3<f32>;
        var le: vec3<f32>;
        var pdf: f32;
        if (F.env.w < 0.5) {
            let z = 1.0 - 2.0 * u.z;
            let r = sqrt(max(1.0 - z * z, 0.0));
            let phi = 2.0 * PI * u.w;
            wi = vec3<f32>(r * cos(phi), r * sin(phi), z);
            le = F.env.rgb;
            pdf = 0.25 * INV_PI;
        } else {
            let ls = sample_env(vec3<f32>(0.0, 0.0, 1.0), u.zw);
            wi = ls.wi;
            le = ls.le;
            pdf = ls.pdf;
        }
        if (pdf > 0.0) {
            *rays += 1u;
            if (!occluded(p, wi, BIG)) {
                l += le * (hg_phase(wo, wi, g) * vol_transmittance(p, wi, BIG, rng) / pdf);
            }
        }
    }
    return l;
}

struct VolSeg {
    tr: f32,         // transmittance of the segment (delta-tracking estimate: 1, or 0 after a real collision)
    le: vec3<f32>,   // emitted radiance reaching the start of the segment (collision estimator)
    ss: vec3<f32>,   // single-scattered radiance (next-event estimation at the real collision)
}

// The volume along the segment o + t d, t in [0, t_max]: transmittance, emission and (when want_ss and the albedo is
// positive) single scattering. The walk ends at the first real collision, where it adds the emission (1 - albedo) C(x) and
// scatters with probability albedo: the expected values are T, int T sigma_a C dt and int T sigma_s L_in dt.
fn vol_segment(o: vec3<f32>, d: vec3<f32>, t_max: f32, px: vec2<u32>, sidx: u32, depth: u32, want_ss: bool, rays: ptr<function, u32>) -> VolSeg {
    var r: VolSeg;
    r.tr = 1.0;
    r.le = vec3<f32>(0.0);
    r.ss = vec3<f32>(0.0);
    if (!vol_on()) {
        return r;
    }
    let tb = vol_box(o, d, t_max);
    if (tb.x >= tb.y) {
        return r;
    }
    var rng = vrng_seed(px, sidx, 0x00ff0000u + 4u * depth);
    let albedo = V.tf.z;
    var dda = dda_init(o, d, tb.x);
    var t = tb.x;
    var coll = 0u;
    for (var it = 0u; it < VOL_MAX_STEPS; it++) {
        let t_exit = max(min(vmin3(dda.t_next), tb.y), t);
        let maj = textureLoad(vol_major, dda.cell, 0).r;
        if (maj > 0.0) {
            loop {
                t -= log(1.0 - vrng_next(&rng)) / maj;
                if (t >= t_exit) {
                    break;
                }
                coll += 1u;
                let p = o + t * d;
                let m = vol_medium(p);
                if (vrng_next(&rng) < min(m.a / maj, 1.0)) {
                    // a real collision: emission with the absorption fraction, scattering with probability albedo
                    r.tr = 0.0;
                    r.le = (1.0 - albedo) * m.rgb;
                    if (want_ss && albedo > 0.0 && vrng_next(&rng) < albedo) {
                        r.ss = vol_inscatter(p, -d, px, sidx, depth, &rng, rays);
                    }
                    return r;
                }
                if (coll >= VOL_MAX_COLLISIONS) {
                    r.tr = 0.0;
                    return r;
                }
            }
        }
        t = t_exit;
        if (t >= tb.y || !dda_step(&dda)) {
            break;
        }
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------- dielectric media

// Material of a hit (the index in the material table).
fn hit_material(h: Hit) -> u32 {
    if (h.kind == KIND_TRI) {
        return vattr[4u * tris[h.prim].i0 + 3u].w & 0xffffu;
    }
    if (h.kind == KIND_SPHERE) {
        return vattr[F.roots2.z + h.prim].z & 0xffffu;
    }
    return vattr[F.roots2.z + F.roots2.y + h.prim].z & 0xffffu;
}

// Absorption coefficient inside the dielectric of a hit [1 / render unit] (material words 5..7 are 1/m).
fn hit_absorption(h: Hit) -> vec3<f32> {
    let base = F.offs0.x + hit_material(h) * MAT_STRIDE;
    return vec3<f32>(data[base + 5u], data[base + 6u], data[base + 7u]) * V.misc.x;
}
