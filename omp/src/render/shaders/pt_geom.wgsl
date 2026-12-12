// Ray offset, ray-box, watertight triangle, sphere, capsule and the BVH traversal.

// ---------------------------------------------------------------------------------------------------- offset, box

// Offset of a hit point along the geometric normal n, which must face the side of the new ray: the integer-ulp offset of
// Waechter & Binder, "A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing Gems, chapter 6 (2019); the sample
// code is MIT-licensed, Copyright (c) 2019 NVIDIA Corporation (see THIRD_PARTY_NOTICES.md), and the constants are theirs.
fn offset_ray(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let of_i = vec3<i32>(256.0 * n);
    let p_i = bitcast<vec3<f32>>(bitcast<vec3<i32>>(p) + select(of_i, -of_i, p < vec3<f32>(0.0)));
    let p_f = p + (1.0 / 65536.0) * n;
    return select(p_i, p_f, abs(p) < vec3<f32>(1.0 / 32.0));
}

// Smooth shadow terminator geometric origin offset for curved triangles (Hanika 2021, Ray Tracing Gems II Ch. 4):
// projects hit point `p` onto each corner's tangent plane and interpolates by barycentrics `b`, clamped so the offset
// stays strictly on the ray-facing side of the geometric triangle. Returns `p` identically for flat triangles.
fn shadow_terminator_offset(
    p: vec3<f32>,
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    n0: vec3<f32>,
    n1: vec3<f32>,
    n2: vec3<f32>,
    b: vec3<f32>,
    ng: vec3<f32>,
) -> vec3<f32> {
    let d0 = select(0.0, min(0.0, dot(n0, p - v0)), dot(n0, ng) > 0.1);
    let d1 = select(0.0, min(0.0, dot(n1, p - v1)), dot(n1, ng) > 0.1);
    let d2 = select(0.0, min(0.0, dot(n2, p - v2)), dot(n2, ng) > 0.1);
    let p_off = p - (b.x * d0 * n0 + b.y * d1 * n1 + b.z * d2 * n2);
    return select(p, p_off, dot(p_off - p, ng) >= 0.0);
}

// Finite reciprocal direction: the slab test never sees Inf or NaN (fast-math safe).
fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    let s = select(vec3<f32>(-1.0), vec3<f32>(1.0), d >= vec3<f32>(0.0));
    return 1.0 / (s * max(abs(d), vec3<f32>(1e-20)));
}

// Entry distance into the box, or BIG for a miss; t_max is the current closest hit.
fn hit_aabb(bmin: vec3<f32>, bmax: vec3<f32>, o: vec3<f32>, inv_d: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - o) * inv_d;
    let t1 = (bmax - o) * inv_d;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let t_enter = max(max(tn.x, tn.y), max(tn.z, 0.0));
    let t_exit = min(min(tf.x, tf.y), min(tf.z, t_max)) * 1.00000036; // 1 + 2 gamma_3
    return select(BIG, t_enter, t_enter <= t_exit);
}

fn pow2(x: f32) -> f32 {
    return x * x;
}

// ---------------------------------------------------------------------------------------------------- primitives

// Ray-sphere with the precise discriminant (Haines et al. 2019). d is unit length. Nearest root in (t_min, t_max), or -1.
fn hit_sphere(o: vec3<f32>, d: vec3<f32>, c: vec3<f32>, r: f32, t_min: f32, t_max: f32) -> f32 {
    let f = o - c;
    let b = -dot(f, d);
    let l = f + b * d;
    let disc = r * r - dot(l, l);
    if (disc < 0.0) {
        return -1.0;
    }
    let cc = dot(f, f) - r * r;
    let q = b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc);
    let ta = cc / q;
    let tb = q;
    let t0 = min(ta, tb);
    let t1 = max(ta, tb);
    if (t0 > t_min && t0 < t_max) {
        return t0;
    }
    if (t1 > t_min && t1 < t_max) {
        return t1;
    }
    return -1.0;
}

// Entering root only (the caps of a capsule).
fn enter_sphere(o: vec3<f32>, d: vec3<f32>, c: vec3<f32>, r: f32, t_min: f32, t_max: f32) -> f32 {
    let f = o - c;
    let b = -dot(f, d);
    let l = f + b * d;
    let disc = r * r - dot(l, l);
    if (disc < 0.0) {
        return -1.0;
    }
    let cc = dot(f, f) - r * r;
    let q = b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc);
    let t0 = min(cc / q, q);
    return select(-1.0, t0, t0 > t_min && t0 < t_max);
}

// Ray-capsule (segment pa-pb, radius r), entering hit, d unit length. Returns t or -1. The cylinder is solved in the plane
// perpendicular to the axis with the precise discriminant A r^2 - (n . (oa x d))^2 (the form of the sphere test), which has no
// cancellation of terms of the size of the distance to the capsule.
fn hit_capsule(o: vec3<f32>, d: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, r: f32, t_min: f32, t_max: f32) -> f32 {
    let ba = pb - pa;
    let len = length(ba);
    var t = BIG;
    if (len > 1e-20) {
        let n = ba / len;
        let oa = o - pa;
        let dn = dot(d, n);
        let on = dot(oa, n);
        let dp = d - dn * n;
        let op = oa - on * n;
        let a = dot(dp, dp);
        if (a > 1e-12) { // a ray along the axis only meets the end caps
            let disc = a * r * r - pow2(dot(n, cross(oa, d)));
            if (disc < 0.0) {
                return -1.0; // misses the infinite cylinder, hence the capsule
            }
            let bp = -dot(op, dp);
            let c = dot(op, op) - r * r;
            let q = bp + select(-1.0, 1.0, bp >= 0.0) * sqrt(disc);
            let tc = select(bp / a, min(q / a, c / q), q != 0.0);
            let y = on + tc * dn;
            if (y > 0.0 && y < len && tc > t_min && tc < t_max) {
                t = tc;
            }
        }
    }
    let t_a = enter_sphere(o, d, pa, r, t_min, min(t, t_max));
    if (t_a > 0.0) {
        t = t_a;
    }
    let t_b = enter_sphere(o, d, pb, r, t_min, min(t, t_max));
    if (t_b > 0.0) {
        t = t_b;
    }
    return select(-1.0, t, t < BIG);
}

fn capsule_normal(p: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, r: f32) -> vec3<f32> {
    let ba = pb - pa;
    let k = clamp(dot(p - pa, ba) / max(dot(ba, ba), 1e-30), 0.0, 1.0);
    return (p - (pa + k * ba)) / r;
}

// Watertight ray-triangle test (Woop, Benthin & Wald 2013), per-ray precomputation.
const EDGE_TOL: f32 = 4.8e-7; // 4 f32 epsilons: relative rounding band of an edge function
struct WRay {
    o: vec3<f32>,
    kx: u32,
    ky: u32,
    kz: u32,
    sx: f32,
    sy: f32,
    sz: f32,
}

fn wray_make(o: vec3<f32>, d: vec3<f32>) -> WRay {
    let ad = abs(d);
    var kz = 0u;
    if (ad.y > ad.x) {
        kz = 1u;
    }
    if (ad.z > ad[kz]) {
        kz = 2u;
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kx + 1u) % 3u;
    if (d[kz] < 0.0) { // keep the winding
        let tmp = kx;
        kx = ky;
        ky = tmp;
    }
    return WRay(o, kx, ky, kz, d[kx] / d[kz], d[ky] / d[kz], 1.0 / d[kz]);
}

// Returns (t, b0, b1, b2); t < 0 is a miss.
fn hit_tri(r: WRay, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, t_min: f32, t_max: f32) -> vec4<f32> {
    let a = v0 - r.o;
    let b = v1 - r.o;
    let c = v2 - r.o;
    let ax = a[r.kx] - r.sx * a[r.kz];
    let ay = a[r.ky] - r.sy * a[r.kz];
    let bx = b[r.kx] - r.sx * b[r.kz];
    let by = b[r.ky] - r.sy * b[r.kz];
    let cx = c[r.kx] - r.sx * c[r.kz];
    let cy = c[r.ky] - r.sy * c[r.kz];
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    // An edge function within its rounding error of zero counts as inside on both sides, so the ray through a shared edge is
    // reported by both neighbors. (The two triangles evaluate the shared edge in opposite order, and the shader compiler may
    // contract the products into fused multiply-adds differently, so the exact antisymmetry of the formula cannot be relied on.)
    let eu = EDGE_TOL * (abs(cx * by) + abs(cy * bx));
    let ev = EDGE_TOL * (abs(ax * cy) + abs(ay * cx));
    let ew = EDGE_TOL * (abs(bx * ay) + abs(by * ax));
    if ((u < -eu || v < -ev || w < -ew) && (u > eu || v > ev || w > ew)) {
        return vec4<f32>(-1.0);
    }
    let det = u + v + w;
    if (det == 0.0) {
        return vec4<f32>(-1.0);
    }
    let t_scaled = u * (r.sz * a[r.kz]) + v * (r.sz * b[r.kz]) + w * (r.sz * c[r.kz]);
    let inv = 1.0 / det;
    let t = t_scaled * inv;
    if (t <= t_min || t >= t_max) {
        return vec4<f32>(-1.0);
    }
    return vec4<f32>(t, u * inv, v * inv, w * inv);
}

// ---------------------------------------------------------------------------------------------------- traversal

struct Hit {
    t: f32,
    kind: u32,   // KIND_*, NONE for a miss
    prim: u32,   // slot in leaf order
    b: vec3<f32>, // barycentrics of a triangle hit
}

fn new_hit(t_max: f32) -> Hit {
    var h: Hit;
    h.t = t_max;
    h.kind = NONE;
    h.prim = 0u;
    h.b = vec3<f32>(0.0);
    return h;
}

// Closest hit over one primitive kind: near-first traversal with a private stack. The root box is tested here.
fn trace_kind(kind: u32, root: u32, o: vec3<f32>, d: vec3<f32>, inv_d: vec3<f32>, wr: WRay, hit: ptr<function, Hit>) {
    if (hit_aabb(nodes[root].bmin, nodes[root].bmax, o, inv_d, (*hit).t) >= BIG) {
        return;
    }
    let pbase = select(F.roots2.x, F.roots.w, kind == KIND_SPHERE);
    var stack: array<u32, STACK_N>;
    var sp = 0u;
    var ni = root;
    loop {
        let n = nodes[ni];
        if (n.b != 0u) {
            for (var i = 0u; i < n.b; i++) {
                let slot = n.a + i;
                if (kind == KIND_TRI) {
                    let tr = tris[slot];
                    let r = hit_tri(wr, tr.v0, tr.v1, tr.v2, 0.0, (*hit).t);
                    if (r.x > 0.0) {
                        (*hit).t = r.x;
                        (*hit).kind = kind;
                        (*hit).prim = slot;
                        (*hit).b = r.yzw;
                    }
                } else if (kind == KIND_SPHERE) {
                    let cr = prims[pbase + 3u * slot];
                    let t = hit_sphere(o, d, cr.xyz, cr.w, 0.0, (*hit).t);
                    if (t > 0.0) {
                        (*hit).t = t;
                        (*hit).kind = kind;
                        (*hit).prim = slot;
                    }
                } else {
                    let pa = prims[pbase + 3u * slot];
                    let pb = prims[pbase + 3u * slot + 1u];
                    let t = hit_capsule(o, d, pa.xyz, pb.xyz, pa.w, 0.0, (*hit).t);
                    if (t > 0.0) {
                        (*hit).t = t;
                        (*hit).kind = kind;
                        (*hit).prim = slot;
                    }
                }
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            ni = stack[sp];
            continue;
        }
        let l = ni + 1u;
        let rc = n.a;
        let tl = hit_aabb(nodes[l].bmin, nodes[l].bmax, o, inv_d, (*hit).t);
        let tr = hit_aabb(nodes[rc].bmin, nodes[rc].bmax, o, inv_d, (*hit).t);
        if (tl < BIG && tr < BIG) {
            let near = select(rc, l, tl <= tr);
            let far = select(l, rc, tl <= tr);
            stack[sp] = far; // sp < STACK_N: the build caps the depth at 32
            sp += 1u;
            ni = near;
        } else if (tl < BIG) {
            ni = l;
        } else if (tr < BIG) {
            ni = rc;
        } else {
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            ni = stack[sp];
        }
    }
}

// Closest hit of the ray o + t d (d unit length) over all primitives by BVH traversal (tier T1; `intersect` is defined by the
// tier file, pt_trace_bvh.wgsl or pt_trace_rq.wgsl).
fn intersect_bvh(o: vec3<f32>, d: vec3<f32>) -> Hit {
    var hit = new_hit(BIG);
    let inv_d = safe_inv_dir(d);
    let wr = wray_make(o, d);
    if (F.roots.x != NONE) {
        trace_kind(KIND_TRI, F.roots.x, o, d, inv_d, wr, &hit);
    }
    if (F.roots.y != NONE) {
        trace_kind(KIND_SPHERE, F.roots.y, o, d, inv_d, wr, &hit);
    }
    if (F.roots.z != NONE) {
        trace_kind(KIND_CAPSULE, F.roots.z, o, d, inv_d, wr, &hit);
    }
    return hit;
}

// ---------------------------------------------------------------------------------------------------- translucent shadows

// Shadow opacity of triangle i0 (index of the original triangle) at barycentrics b: 0 when the
// no-shadow bit (bit 21, result slice planes) is set, else the corner alphas of the vertex colors.
fn tri_alpha(i0: u32, b: vec3<f32>) -> f32 {
    let pk = vattr[4u * i0 + 3u];
    if (((pk.w >> 21u) & 1u) != 0u) {
        return 0.0;
    }
    return dot(b, vec3<f32>(f32(pk.x >> 24u), f32(pk.y >> 24u), f32(pk.z >> 24u))) / 255.0;
}

// Opacity of the sphere whose records start at prims[b], at the hit o + t d (the two octant colors may differ in alpha).
fn sphere_alpha(b: u32, o: vec3<f32>, d: vec3<f32>, t: f32) -> f32 {
    let cr = prims[b];
    let q = prims[b + 1u];
    let pk = bitcast<vec4<u32>>(prims[b + 2u]);
    let nout = normalize(o + t * d - cr.xyz);
    let vb = quat_rot(vec4<f32>(q.x, -q.y, -q.z, -q.w), nout);
    let odd = (select(0u, 1u, vb.x < 0.0) ^ select(0u, 1u, vb.y < 0.0) ^ select(0u, 1u, vb.z < 0.0)) != 0u;
    return f32(select(pk.x, pk.y, odd) >> 24u) / 255.0;
}

// Opacity of the capsule whose records start at prims[b].
fn capsule_alpha(b: u32) -> f32 {
    return f32(bitcast<u32>(prims[b + 2u].x) >> 24u) / 255.0;
}

// A shadow ray that meets a translucent surface is blocked with the probability alpha (the camera and BSDF rays continue through it
// with probability 1 - alpha, so the two agree on average). The draw is a hash of the ray and the primitive: it does not depend on the
// pixel, sample or tile, and independent hits multiply their transmittances. alpha >= 1 always blocks.
fn shadow_blocks(o: vec3<f32>, d: vec3<f32>, alpha: f32, key: u32) -> bool {
    if (alpha <= 0.0) {
        return false;
    }
    if (alpha >= 0.9999) {
        return true;
    }
    let h1 = pcg4d(vec4<u32>(bitcast<u32>(o.x), bitcast<u32>(o.y), bitcast<u32>(o.z), key));
    let h2 = pcg4d(h1 ^ vec4<u32>(bitcast<u32>(d.x), bitcast<u32>(d.y), bitcast<u32>(d.z), 0x5bd1e995u));
    return u01(h2.x) < alpha;
}

// Whether anything blocks the segment (0, t_max): no ordering, returns on the first blocking hit. When the scene has translucent
// surfaces (FLAG_TRANSPARENT) each hit blocks with the probability of its opacity (shadow_blocks), for all three primitive kinds.
fn occluded_kind(kind: u32, root: u32, o: vec3<f32>, d: vec3<f32>, inv_d: vec3<f32>, wr: WRay, t_max: f32) -> bool {
    if (hit_aabb(nodes[root].bmin, nodes[root].bmax, o, inv_d, t_max) >= BIG) {
        return false;
    }
    let pbase = select(F.roots2.x, F.roots.w, kind == KIND_SPHERE);
    let check_meta = (F.cfg.y & FLAG_TRANSPARENT) != 0u;
    var stack: array<u32, STACK_N>;
    var sp = 0u;
    var ni = root;
    loop {
        let n = nodes[ni];
        if (n.b != 0u) {
            for (var i = 0u; i < n.b; i++) {
                let slot = n.a + i;
                let key = slot ^ (kind << 28u);
                if (kind == KIND_TRI) {
                    let tr = tris[slot];
                    let r = hit_tri(wr, tr.v0, tr.v1, tr.v2, 0.0, t_max);
                    if (r.x > 0.0) {
                        if (!check_meta || shadow_blocks(o, d, tri_alpha(tr.i0, r.yzw), key)) {
                            return true;
                        }
                    }
                } else if (kind == KIND_SPHERE) {
                    let cr = prims[pbase + 3u * slot];
                    let t = hit_sphere(o, d, cr.xyz, cr.w, 0.0, t_max);
                    if (t > 0.0) {
                        if (!check_meta || shadow_blocks(o, d, sphere_alpha(pbase + 3u * slot, o, d, t), key)) {
                            return true;
                        }
                    }
                } else {
                    let pa = prims[pbase + 3u * slot];
                    let pb = prims[pbase + 3u * slot + 1u];
                    let t = hit_capsule(o, d, pa.xyz, pb.xyz, pa.w, 0.0, t_max);
                    if (t > 0.0) {
                        if (!check_meta || shadow_blocks(o, d, capsule_alpha(pbase + 3u * slot), key)) {
                            return true;
                        }
                    }
                }
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            ni = stack[sp];
            continue;
        }
        let l = ni + 1u;
        let rc = n.a;
        let tl = hit_aabb(nodes[l].bmin, nodes[l].bmax, o, inv_d, t_max);
        let tr = hit_aabb(nodes[rc].bmin, nodes[rc].bmax, o, inv_d, t_max);
        if (tl < BIG && tr < BIG) {
            stack[sp] = rc;
            sp += 1u;
            ni = l;
        } else if (tl < BIG) {
            ni = l;
        } else if (tr < BIG) {
            ni = rc;
        } else {
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            ni = stack[sp];
        }
    }
    return false;
}

fn occluded_bvh(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> bool {
    let inv_d = safe_inv_dir(d);
    let wr = wray_make(o, d);
    if (F.roots.x != NONE && occluded_kind(KIND_TRI, F.roots.x, o, d, inv_d, wr, t_max)) {
        return true;
    }
    if (F.roots.y != NONE && occluded_kind(KIND_SPHERE, F.roots.y, o, d, inv_d, wr, t_max)) {
        return true;
    }
    if (F.roots.z != NONE && occluded_kind(KIND_CAPSULE, F.roots.z, o, d, inv_d, wr, t_max)) {
        return true;
    }
    return false;
}
