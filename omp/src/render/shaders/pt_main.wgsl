// Integrator: unidirectional path tracing with next-event estimation to the sun and the
// environment, multiple importance sampling (power heuristic), Russian roulette, and the data-faithful colormap pipeline,
// and the volume (shaders/vol_track.wgsl): along the camera ray always, along secondary and shadow
// rays when the volume asks for it (VOL_FLAG_SECONDARY). Entry points: pt_main (one sample per pixel of a tile) and trace_main (closest hit of given rays).

fn flag(f: u32) -> bool {
    return (F.cfg.y & f) != 0u;
}

// G-buffer of the first hit of the current sample (live renders): position (render space), field value, shading normal, id
// (kind << 16 | material; -1: the camera ray found no surface), albedo, and 1 in `g_scalar` when the shading is the scalar S of
// the data-faithful colormap pipeline (radiance = albedo * S).
var<private> g_pos: vec3<f32>;
var<private> g_val: f32;
var<private> g_nrm: vec3<f32>;
var<private> g_id: f32 = -1.0;
var<private> g_alb: vec3<f32>;
var<private> g_scalar: f32;

// ---------------------------------------------------------------------------------------------------- ground

// Distance to the ground plane z = F.stage.y along o + t d, in (0, t_max); BIG when the ray misses it.
fn ground_t(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> f32 {
    if (abs(d.z) < 1.0e-12) {
        return BIG;
    }
    let t = (F.stage.y - o.z) / d.z;
    return select(BIG, t, t > 0.0 && t < t_max);
}

fn ground_mode() -> u32 {
    return u32(F.stage.x + 0.5);
}

// Closest hit including the ground: the plane (mode 1) for every ray, the shadow catcher (mode 2) for camera rays only.
fn intersect_all(o: vec3<f32>, d: vec3<f32>, camera: bool) -> Hit {
    var h = intersect(o, d);
    let gm = ground_mode();
    if (gm == 1u || (gm == 2u && camera)) {
        let t = ground_t(o, d, h.t);
        if (t < BIG) {
            h.t = t;
            h.kind = KIND_GROUND;
            h.prim = 0u;
            h.b = vec3<f32>(0.0);
        }
    }
    return h;
}

// Shadow rays: the ground plane occludes (the catcher does not).
fn occluded_all(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> bool {
    if (ground_mode() == 1u && ground_t(o, d, t_max) < BIG) {
        return true;
    }
    return occluded(o, d, t_max);
}

// The shadow opacity of the catcher at p for one sample: 1 - (light received) / (light received without the scene), estimated with
// the control variate 1 - E_occ / E_ground = X (1 - V) / E_ground summed over the two light samples (X = lum(L) cos / p, the
// irradiance estimate of a light sample, V its visibility; E_ground = F.stage.w is exact), clamped to [0, 1] per sample. Exactly 0
// where nothing occludes the lights.
fn catcher_shadow(px: vec2<u32>, p: vec3<f32>, sidx: u32, rays: ptr<function, u32>) -> f32 {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    let o_sh = offset_ray(p, n);
    var occl = 0.0;
    for (var which = 0u; which < 2u; which++) {
        let u = rand4(px, sidx, 1u + which, F.cfg.z);
        var ls: LightSample;
        if (which == 0u) {
            if (!has_sun()) {
                continue;
            }
            ls = sample_sun(u.xy);
        } else {
            if (!has_env()) {
                continue;
            }
            ls = sample_env(n, u.xy);
            if (ls.pdf > 0.0 && ls.wi.z > 0.0) {
                ls.le = env_lookup_upper(ls.wi);
            }
        }
        if (ls.pdf <= 0.0 || ls.wi.z <= 0.0) {
            continue;
        }
        *rays += 1u;
        if (occluded(o_sh, ls.wi, BIG)) {
            occl += lum(ls.le) * ls.wi.z / ls.pdf;
        }
    }
    // per sample in [0, 1]: one estimate can exceed 1 (or the background would go negative); the clamp biases only partly
    // shadowed pixels at low sample counts, and an unshadowed pixel stays exactly 0
    return clamp(occl / max(F.stage.w, 1.0e-30), 0.0, 1.0);
}

// The lobe a path vertex samples: the standard material, or the rough dielectric of a transmissive one (relative index eta of the
// side the ray arrives from, the compensation ecomp).
struct Lobe {
    diel: bool,
    eta: f32,
    ecomp: f32,
}

// Geometrically derived shadow terminator attenuation (Chiang, Li & Burley 2019, SIGGRAPH Talks):
// smoothly tapers irradiance to zero as the light approaches the geometric horizon dot(ng, wi) -> 0+.
fn shadow_terminator(ng: vec3<f32>, ns: vec3<f32>, wi: vec3<f32>) -> f32 {
    let ng_ns = dot(ng, ns);
    if (ng_ns >= 0.9999) {
        return 1.0;
    }
    let ng_wi = dot(ng, wi);
    let ns_wi = dot(ns, wi);
    if (ng_wi <= 0.0 || ns_wi <= 0.0 || ng_ns <= 0.0) {
        return 0.0;
    }
    let g = min(1.0, ng_wi / (ns_wi * ng_ns));
    return clamp(-g * g * g + g * g + g, 0.0, 1.0);
}

// Conservative indirect-only firefly clamp (depth >= 1, cinematic mode): caps per-bounce display-referred
// contributions at 50.0 while preserving chromaticity, leaving direct light and furnace (<= 1.0) untouched.
fn clamp_indirect(c: vec3<f32>, depth: u32, data_faithful: bool) -> vec3<f32> {
    if (data_faithful || depth == 0u) {
        return c;
    }
    let cap = 50.0 / max(F.light.z, 1.0e-6);
    let mx = max3(c);
    return select(c, c * (cap / mx), mx > cap);
}

// Direct light of one light at a vertex: a sample of the light, a shadow ray, MIS against the BSDF density. `which` is 0 for
// the sun, 1 for the environment. Both lights are sampled at every vertex (no selection between them, so a plane lit by the
// sun and the sky has no noise from the choice of light); their densities carry no selection probability. A rough dielectric
// lobe receives its reflection only (light from the other side would have to pass through the body).
fn nee_light(px: vec2<u32>, which: u32, s: Surf, bs: Basis, wo_l: vec3<f32>, alb: vec3<f32>, lobe: Lobe, depth: u32, sidx: u32, rays: ptr<function, u32>) -> vec3<f32> {
    let u = rand4(px, sidx, 16u * depth + 1u + which, F.cfg.z);
    var ls: LightSample;
    if (which == 0u) {
        if (!has_sun()) {
            return vec3<f32>(0.0);
        }
        ls = sample_sun(u.xy);
    } else {
        if (!has_env()) {
            return vec3<f32>(0.0);
        }
        ls = sample_env(s.ns, u.xy);
    }
    let cos_n = dot(ls.wi, s.ns);
    if (ls.pdf <= 0.0 || cos_n <= 0.0 || dot(ls.wi, s.ng) <= 0.0) {
        return vec3<f32>(0.0);
    }
    *rays += 1u;
    let o_sh = offset_ray(s.p_shadow, s.ng);
    let skip_test = (which == 0u && flag(FLAG_NO_SHADOW)) || (which == 1u && flag(FLAG_NO_AO));
    if (!skip_test && occluded_all(o_sh, ls.wi, BIG)) {
        return vec3<f32>(0.0);
    }
    let wi_l = to_local(bs, ls.wi);
    var f: vec3<f32>;
    var pb: f32;
    if (lobe.diel) {
        let fp = diel_refl(s.mat, wo_l, wi_l, lobe.eta, lobe.ecomp);
        f = vec3<f32>(fp.x);
        pb = fp.y;
    } else {
        f = bsdf_eval(s.mat, alb, wo_l, wi_l);
        pb = bsdf_pdf(s.mat, alb, wo_l, wi_l);
    }
    if (vol_on() && vol_secondary()) {
        var vr = vrng_seed(px, sidx, 0x00ee0000u + 4u * depth + which);
        f = f * vol_transmittance(o_sh, ls.wi, BIG, &vr);
    }
    var cos_eff = cos_n;
    if (!flag(FLAG_FLAT) && dot(s.ns, s.ng) < 0.9999) {
        cos_eff *= shadow_terminator(s.ng, s.ns, ls.wi);
    }
    if (ls.delta) {
        return f * ls.le * cos_eff / ls.pdf;
    }
    let w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pb * pb);
    return f * ls.le * (cos_eff * w / ls.pdf);
}

struct Result {
    rgb: vec3<f32>,
    hit: f32,
    clipped: bool,
}

// The volume in front of the first surface (or of the background) over a sample: display-referred radiance `l` of the camera
// segment and its transmittance `tr`. The surface result is seen through it, and the coverage becomes the opacity
// 1 - tr (+ tr where a surface is hit): the caller's compositing over the background then gives L + T L_bg, and an
// optically thick emission-absorption region shows the transfer-function color exactly.
fn vol_composite(r: Result, l: vec3<f32>, tr: f32) -> Result {
    var o = r;
    o.rgb = l + tr * r.rgb;
    o.hit = (1.0 - tr) + tr * r.hit;
    return o;
}

// One path sample. Returns display-referred linear RGB (exposure applied) and whether the camera ray hit geometry.
fn radiance(px: vec2<u32>, o_in: vec3<f32>, d_in: vec3<f32>, sidx: u32, rays: ptr<function, u32>) -> Result {
    var res: Result;
    res.rgb = vec3<f32>(0.0);
    res.hit = 0.0;
    res.clipped = false;
    let seed = F.cfg.z;
    let max_depth = F.cfg.x;
    let data_faithful = flag(FLAG_DATA_FAITHFUL);
    let flat_mode = flag(FLAG_FLAT);
    var o = o_in;
    var d = d_in;
    var beta = vec3<f32>(1.0);
    var l_sum = vec3<f32>(0.0);
    var depth = 0u;
    var passes = 0u;
    var prev_delta = true;
    var prev_pdf = 0.0;
    var prev_ns = vec3<f32>(0.0, 0.0, 1.0);
    var eta_scale = 1.0;
    var prim_cmap = false;
    var prim_alb = vec3<f32>(1.0);
    // volume of the camera segment (display-referred) and its transmittance
    var vf_l = vec3<f32>(0.0);
    var vf_tr = 1.0;
    // absorption coefficient of the dielectric the path is inside [1 / render unit] (Beer-Lambert, e.g. water)
    var medium = vec3<f32>(0.0);
    loop {
        *rays += 1u;
        let h = intersect_all(o, d, depth == 0u);
        // Beer-Lambert inside an absorbing dielectric (a path that escapes from inside one is absorbed)
        if (any(medium > vec3<f32>(0.0))) {
            if (h.kind == NONE) {
                beta = vec3<f32>(0.0);
            } else {
                beta = beta * exp(-medium * h.t);
            }
        }
        // the volume along this segment: always for the camera ray, for the later segments when it acts on secondary rays
        // (a ray that passes through a partly transparent surface continues with a new segment: `passes` keeps the random
        // streams of the segments apart, so their transmittances are independent and their product unbiased)
        if (vol_on() && (depth == 0u || vol_secondary())) {
            let t_seg = select(h.t, BIG, h.kind == NONE);
            let vs = vol_segment(o, d, t_seg, px, sidx, depth + 64u * passes, true, rays);
            if (depth == 0u) {
                // data-faithful: the emission is display-referred (the legend color for an opaque region); cinematic: radiance
                vf_l += vf_tr * (vs.le * select(F.light.z, 1.0, data_faithful) + vs.ss * F.light.z);
                vf_tr *= vs.tr;
            } else {
                l_sum += clamp_indirect(beta * (vs.le + vs.ss), depth, data_faithful);
                beta = beta * vs.tr;
            }
        }
        if (h.kind == NONE) {
            if (depth == 0u) {
                // camera ray escapes: the environment when it is the background (scene-referred, exposure applied as for the
                // surfaces), else the background color is composited by the caller
                if (F.stage2.y > 0.5) {
                    res.rgb = env_lookup(d) * F.light.z;
                    res.hit = 1.0;
                }
                return vol_composite(res, vf_l, vf_tr);
            }
            // escape: environment and sun disc, weighted against the light sampling of the previous vertex
            if (has_env()) {
                var w = 1.0;
                if (!prev_delta) {
                    let pl = F.light.y * env_pdf(prev_ns, d);
                    w = prev_pdf * prev_pdf / max(prev_pdf * prev_pdf + pl * pl, 1.0e-30);
                }
                l_sum += clamp_indirect(beta * env_lookup(d) * w, depth, data_faithful);
            }
            if (has_sun() && F.sun_dir.w > 0.0 && in_sun_disc(d)) {
                var w = 1.0;
                if (!prev_delta) {
                    let pl = sun_pdf();
                    w = prev_pdf * prev_pdf / max(prev_pdf * prev_pdf + pl * pl, 1.0e-30);
                }
                l_sum += clamp_indirect(beta * F.sun_rad.rgb * w, depth, data_faithful);
            }
            break;
        }
        if (h.kind == KIND_GROUND && ground_mode() == 2u) {
            // the shadow catcher (camera rays only): the background darkened by the shadow ratio. With the environment as the
            // background the pixel is that, opaque; else it is black with the shadow opacity as coverage, which the caller's
            // compositing turns into background * (1 - opacity) (and the linear image carries the opacity in alpha).
            let p = o + h.t * d;
            if (d.z < 0.0) {
                let sh = catcher_shadow(px, vec3<f32>(p.x, p.y, F.stage.y), sidx, rays);
                if (F.stage2.y > 0.5) {
                    res.rgb = env_lookup(d) * F.light.z * (1.0 - sh);
                    res.hit = 1.0;
                } else {
                    res.rgb = vec3<f32>(0.0);
                    res.hit = sh;
                }
            }
            return vol_composite(res, vf_l, vf_tr);
        }
        var s = fetch_surface(h, o, d);
        // Result slices (no_shadow) are visible to camera rays only: secondary rays pass straight
        // through so slices never cast indirect/AO shadows or block sky light.
        if (depth > 0u && s.no_shadow && passes < 64u) {
            passes += 1u;
            o = offset_ray(s.p, -s.ng);
            continue;
        }
        // a smooth-shading normal that faces away from the viewer (silhouettes of coarse meshes) would make the local wo.z <= 0
        // and kill the path (a black rim): shade with the geometric normal there
        if (dot(-d, s.ns) <= 1.0e-6) {
            s.ns = s.ng;
        }
        // coverage: the ray continues through the surface with probability 1 - opacity
        if (s.opacity < 1.0 && passes < 64u) {
            let ur = rand4(px, sidx, 16u * depth + 8u + (passes & 3u), seed).x;
            passes += 1u;
            if (ur >= s.opacity) {
                o = offset_ray(s.p, -s.ng);
                continue;
            }
        }
        if (depth == 0u) {
            res.hit = 1.0;
            g_pos = s.p;
            g_val = s.val;
            g_nrm = s.ns;
            g_id = f32((h.kind << 16u) | s.mat_id);
            g_alb = select(vec3<f32>(1.0), s.albedo, s.mat.kind == 0u);
            g_scalar = select(0.0, 1.0, s.cmap && data_faithful && s.mat.kind == 0u && !s.unlit && !flat_mode);
        }
        if (s.mat.kind == 2u) {
            l_sum += clamp_indirect(beta * s.mat.emit, depth, data_faithful); // emitters are hit by BSDF sampling only (weight 1)
            break;
        }
        if (s.unlit && depth == 0u) {
            // colors that are not shaded: final in the data-faithful modes; in cinematic mode they pass the view transform
            // like every other pixel (the accumulation holds the mean per pixel, not per surface)
            res.rgb = s.albedo;
            return vol_composite(res, vf_l, vf_tr);
        }
        var alb = s.albedo;
        var mat = s.mat;
        if (s.cmap) {
            mat.kind = 0u;
            mat.spec = false;
            mat.metallic = 0.0;
            // the legend stays true: no transmission, emission, diffuse roughness or edge tint on colormapped surfaces (textures are not read for them)
            mat.trans = 0.0;
            mat.emit = vec3<f32>(0.0);
            mat.diffuse_rough = 0.0;
            mat.edge_tint = vec3<f32>(1.0);
            if (data_faithful) {
                if (depth == 0u) {
                    prim_cmap = true;
                    prim_alb = s.albedo;
                    if (flat_mode) {
                        res.rgb = s.albedo; // flat variant: the legend color on every face
                        return vol_composite(res, vf_l, vf_tr);
                    }
                    alb = vec3<f32>(1.0); // white proxy: the path gives the achromatic shading S
                } else {
                    alb = vec3<f32>(lum(s.albedo)); // no hue of the field bleeds onto other surfaces
                }
            }
        }
        // emission of a standard surface (both sides): found by the BSDF samples only (no light sampling of emitters), weight 1
        if (mat.kind == 0u && max3(mat.emit) > 0.0) {
            l_sum += clamp_indirect(beta * mat.emit, depth, data_faithful);
        }
        // a transmissive material: the rough dielectric lobe with probability (1 - metallic) transmission (one-sample estimate of
        // the mixture), else the standard material with the metallic share of what remains
        var lobe: Lobe;
        lobe.diel = false;
        lobe.eta = 1.0;
        lobe.ecomp = 1.0;
        var smooth_diel = false;
        if (mat.kind == 0u && mat.trans > 0.0) {
            let p_tr = (1.0 - mat.metallic) * mat.trans;
            let us = rand4(px, sidx, 16u * depth + 12u, seed).x;
            if (us < p_tr) {
                lobe.diel = true;
                lobe.eta = select(1.0 / mat.ior, mat.ior, s.front);
                smooth_diel = alpha_of(mat.rough) <= 2.5e-3;
            } else {
                mat.metallic = min(mat.metallic / max(1.0 - p_tr, 1.0e-6), 1.0);
            }
        }
        s.mat = mat;
        if (depth >= max_depth) {
            break; // beyond the last vertex: only emitters and the environment count (handled above)
        }
        let bs = make_basis(s.ns);
        let wo_l = to_local(bs, -d);
        if (lobe.diel && !smooth_diel) {
            lobe.ecomp = diel_albedo(mat, s.front, wo_l.z);
        }
        if (mat.kind == 0u && !smooth_diel) {
            let nee_sum = nee_light(px, 0u, s, bs, wo_l, alb, lobe, depth, sidx, rays) + nee_light(px, 1u, s, bs, wo_l, alb, lobe, depth, sidx, rays);
            l_sum += clamp_indirect(beta * nee_sum, depth, data_faithful);
        }
        // continue the path
        let u = rand4(px, sidx, 16u * depth, seed);
        // Pass (u.x, u.y) as the 2D direction sample so VNDF / cosine hemisphere use the (0, m, 2)-net pair and u.z for lobe / Fresnel selection.
        let u_bsdf = vec3<f32>(u.z, u.x, u.y);
        var wi_w: vec3<f32>;
        var new_delta = false;
        if (lobe.diel && smooth_diel) {
            // smooth transmissive: delta reflection / refraction (exact Fresnel), the refracted light tinted by the base color
            let g = glass_sample(wo_l, s.front, mat.ior, u.x);
            if (g.wi.z < 0.0) {
                medium = vec3<f32>(0.0);
                beta = beta * alb;
            }
            wi_w = to_world(bs, g.wi);
            beta = beta * g.w;
            eta_scale = eta_scale * g.eta2;
            new_delta = true;
            prev_pdf = 1.0;
        } else if (lobe.diel) {
            let ds = diel_sample(mat, alb, wo_l, lobe.eta, lobe.ecomp, u_bsdf);
            if (!ds.ok) {
                break;
            }
            if (!ds.refl) {
                medium = vec3<f32>(0.0);
            }
            wi_w = to_world(bs, ds.wi);
            beta = beta * ds.w;
            eta_scale = eta_scale * ds.eta2;
            prev_pdf = ds.pdf;
            // a refracted ray has no light sample on its side: an emitter it reaches counts with weight 1
            new_delta = !ds.refl;
        } else if (mat.kind == 1u) {
            let g = glass_sample(wo_l, s.front, mat.ior, u.x);
            if (g.wi.z < 0.0) {
                // refraction: into the dielectric from the outside, or out of it
                medium = select(vec3<f32>(0.0), hit_absorption(h), s.front);
            }
            wi_w = to_world(bs, g.wi);
            beta = beta * g.w;
            eta_scale = eta_scale * g.eta2;
            new_delta = true;
            prev_pdf = 1.0;
        } else {
            let bsmp = bsdf_sample(mat, alb, wo_l, u_bsdf);
            if (!bsmp.ok) {
                break;
            }
            wi_w = to_world(bs, bsmp.wi);
            beta = beta * (bsmp.f * (bsmp.wi.z / bsmp.pdf));
            prev_pdf = bsmp.pdf;
        }
        prev_delta = new_delta;
        prev_ns = s.ns;
        o = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
        d = wi_w;
        depth += 1u;
        if (depth >= 3u) {
            // Russian roulette (the eta scale keeps glass interiors alive)
            let p = clamp(max3(beta) * eta_scale, 0.05, 1.0);
            if (u.w >= p) {
                break;
            }
            beta = beta / p;
        }
    }
    var rgb = l_sum * F.light.z;
    if (prim_cmap) {
        // The clamp acts per sample, so the pixel converges to E[min(S, S_max)] rather than min(E[S], S_max); with the default
        // key light S <= 0.976 < S_max and nothing is clipped (the clipped-sample counter reports when it happens).
        let s_val = F.light.z * lum(l_sum);
        res.clipped = s_val > F.light.w;
        rgb = prim_alb * min(s_val, F.light.w);
    }
    res.rgb = rgb;
    return vol_composite(res, vf_l, vf_tr);
}

@compute @workgroup_size(8, 8, 1)
fn pt_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= T.rect.z || gid.y >= T.rect.w) {
        return;
    }
    let px = vec2<u32>(T.rect.x + gid.x, T.rect.y + gid.y);
    if (px.x >= F.img.x || px.y >= F.img.y) {
        return;
    }
    let sidx = T.smp.x;
    var jit = vec2<f32>(0.5, 0.5);
    if (!flag(FLAG_NO_JITTER)) {
        jit = rand4(px, sidx, 0x7fff0000u, F.cfg.z).xy;
    }
    let sx = f32(px.x) + jit.x - F.cam_c.x;
    let sy = F.cam_c.y - (f32(px.y) + jit.y);
    var o = F.cam_o.xyz;
    var d = F.cam_f.xyz;
    if (F.cam_c.w > 0.5) {
        o = o + (sx * F.cam_r.xyz + sy * F.cam_u.xyz) / F.cam_c.z;
    } else {
        d = normalize(F.cam_f.xyz * F.cam_c.z + sx * F.cam_r.xyz + sy * F.cam_u.xyz);
    }
    var rays = 0u;
    g_id = -1.0;
    var r = radiance(px, o, d, sidx, &rays);
    var bad = 0u;
    if (is_bad(r.rgb.x) || is_bad(r.rgb.y) || is_bad(r.rgb.z)) {
        r.rgb = vec3<f32>(0.0);
        bad = 1u;
    }
    let idx = px.y * F.img.x + px.x;
    if (flag(FLAG_LIVE) && T.smp.y == 1u) {
        rayio[3u * idx] = vec4<f32>(g_pos, g_val);
        rayio[3u * idx + 1u] = vec4<f32>(g_nrm, g_id);
        rayio[3u * idx + 2u] = vec4<f32>(g_alb, g_scalar);
    }
    accum[idx] = accum[idx] + vec4<f32>(r.rgb, r.hit);
    atomicAdd(&counters[0], rays);
    atomicAdd(&counters[1], 1u);
    if (bad != 0u) {
        atomicAdd(&counters[2], 1u);
    }
    if (r.clipped) {
        atomicAdd(&counters[3], 1u);
    }
}

// Closest hit of given rays (the BVH checks and the incoherent ray benchmark), optionally with a shadow-ray test. rayio[2 i], rayio[2 i + 1] = origin, direction
// of ray i; the result goes to rayio[2 n + 2 i] = (t, kind, slot, 0) and rayio[2 n + 2 i + 1] = barycentrics, kind = -1 for a
// miss; n = T.smp.w is the number of rays. One dispatch handles T.smp.z rays starting at ray T.smp.y.
@compute @workgroup_size(64, 1, 1)
fn trace_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= T.smp.z) {
        return;
    }
    let n = T.smp.w;
    let i = T.smp.y + gid.x;
    let o = rayio[2u * i].xyz;
    let d = rayio[2u * i + 1u].xyz;
    // origin w > 0: also the shadow-ray test occluded(o, d, w), returned in b.w (1 occluded, 0 free)
    let t_occ = rayio[2u * i].w;
    let h = intersect(o, d);
    var a = vec4<f32>(-1.0, -1.0, 0.0, 0.0);
    var b = vec4<f32>(0.0);
    if (h.kind != NONE) {
        a = vec4<f32>(h.t, f32(h.kind), f32(h.prim), 0.0);
        b = vec4<f32>(h.b, 0.0);
    }
    if (t_occ > 0.0) {
        b.w = select(0.0, 1.0, occluded(o, d, t_occ));
    }
    rayio[2u * n + 2u * i] = a;
    rayio[2u * n + 2u * i + 1u] = b;
}
