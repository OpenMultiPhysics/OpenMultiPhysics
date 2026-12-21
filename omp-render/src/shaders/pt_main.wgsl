// Integrator: unidirectional path tracing with next-event estimation to the sun and the
// environment, multiple importance sampling (power heuristic), Russian roulette, and the data-faithful colormap pipeline,
// and the volume (shaders/vol_track.wgsl): along the camera ray always, along secondary and shadow
// rays when the volume asks for it (VOL_FLAG_SECONDARY). Entry points: pt_main (one sample per pixel of a tile) and trace_main (closest hit of given rays).

fn flag(f: u32) -> bool {
    return (F.cfg.y & f) != 0u;
}

// G-buffer of the primary hit of the current sample (live renders): position (render space), field value, shading normal, id
// (kind << 16 | material; -1: no surface), albedo, 1 in `g_scalar` when the shading is the scalar S of the data-faithful
// colormap pipeline (-1 for smooth refractive surfaces), and accumulated foreground radiance + background weight in `g_fg_*`.
var<private> g_pos: vec3<f32>;
var<private> g_val: f32;
var<private> g_nrm: vec3<f32>;
var<private> g_id: f32 = -1.0;
var<private> g_alb: vec3<f32>;
var<private> g_scalar: f32;
var<private> g_fg_l: vec3<f32>;
var<private> g_fg_w: f32;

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

// Shadow transmittance along (0, t_max): ground plane blocks completely, else delegates to `shadow_trans`.
fn shadow_trans_all(o: vec3<f32>, d: vec3<f32>, t_max: f32, allow_glass: bool) -> vec3<f32> {
    if (ground_mode() == 1u && ground_t(o, d, t_max) < BIG) {
        return vec3<f32>(0.0);
    }
    return shadow_trans(o, d, t_max, allow_glass);
}

// The shadow opacity of the catcher at p for one sample: 1 - (light received) / (light received without the scene), estimated with
// the control variate 1 - E_occ / E_ground = X (1 - V) / E_ground summed over the two light samples (X = lum(L) cos / p, the
// irradiance estimate of a light sample, V its transmittance; E_ground = F.stage.w is exact), clamped to [0, 1] per sample.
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
        let vis = lum(shadow_trans(o_sh, ls.wi, BIG, true));
        if (vis < 1.0) {
            occl += (1.0 - vis) * lum(ls.le) * ls.wi.z / ls.pdf;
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

// Direct light at a vertex for both sun (which == 0) and environment (which == 1).
// For transmissive Standard materials (0 < trans < 1), evaluates the exact mixture expectation of the
// standard base BRDF (weight 1 - p_tr) and rough dielectric reflection (weight p_tr) using the same shadow ray.
fn nee_direct(
    px: vec2<u32>,
    s: Surf,
    bs: Basis,
    wo_l: vec3<f32>,
    alb: vec3<f32>,
    beta4: vec4<f32>,
    mat: Mat,
    diffuse_depth: u32,
    max_depth: u32,
    bounce_dim: u32,
    sidx: u32,
    rays: ptr<function, u32>,
) -> vec3<f32> {
    if (mat.kind != 0u) {
        return vec3<f32>(0.0);
    }
    let has_trans = mat.trans > 0.0;
    let p_tr = select(0.0, (1.0 - mat.metallic) * mat.trans, has_trans);
    let smooth_diel = has_trans && alpha_of(mat.rough) <= 2.5e-3;
    let w_std = 1.0 - p_tr;
    if (w_std <= 0.0 && smooth_diel) {
        return vec3<f32>(0.0);
    }
    var mat_std = mat;
    if (has_trans) {
        mat_std.metallic = min(mat.metallic / max(1.0 - p_tr, 1.0e-6), 1.0);
    }
    let eta = select(1.0 / mat.ior, mat.ior, s.front);
    var ecomp = 1.0;
    if (has_trans && !smooth_diel && p_tr > 0.0) {
        ecomp = diel_albedo(mat, s.front, wo_l.z);
    }
    let o_sh = offset_ray(s.p_shadow, s.ng);
    var total = vec3<f32>(0.0);
    for (var which = 0u; which < 2u; which++) {
        let u = rand4(px, sidx, 16u * bounce_dim + 1u + which, F.cfg.z);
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
            ls = sample_env(s.ns, u.xy);
        }
        let cos_n = dot(ls.wi, s.ns);
        if (ls.pdf <= 0.0 || cos_n <= 0.0 || dot(ls.wi, s.ng) <= 0.0) {
            continue;
        }
        *rays += 1u;
        let skip_test = (which == 0u && flag(FLAG_NO_SHADOW)) || (which == 1u && flag(FLAG_NO_AO));
        let allow_glass = (which == 0u) || (max_depth == 1u && diffuse_depth == 0u);
        var tr_sh = vec3<f32>(1.0);
        if (!skip_test) {
            tr_sh = shadow_trans_all(o_sh, ls.wi, BIG, allow_glass);
            if (max3(tr_sh) <= 0.0) {
                continue;
            }
        }
        if (vol_on() && vol_secondary()) {
            tr_sh = tr_sh * vol_transmittance(o_sh, ls.wi, BIG, u.z);
            if (max3(tr_sh) <= 0.0) {
                continue;
            }
        }
        let wi_l = to_local(bs, ls.wi);
        var cos_eff = cos_n;
        if (!flag(FLAG_FLAT) && dot(s.ns, s.ng) < 0.9999) {
            cos_eff *= shadow_terminator(s.ng, s.ns, ls.wi);
        }
        if (SPEC_ON) {
            var ls_4: vec4<f32>;
            if (which == 0u) {
                ls_4 = spec_sun_fast(ls.le);
            } else {
                ls_4 = spec_rgb_fast(ls.le);
            }
            let tr_4 = spec_rgb_fast(tr_sh);
            let alb_4 = spec_rgb_fast(alb);
            var contrib4 = vec4<f32>(0.0);
            if (w_std > 0.0) {
                let f_4 = bsdf_eval_spec4(mat_std, alb_4, wo_l, wi_l);
                // MIS pdf uses un-spectralized alb so it matches bsdf_sample identically.
                let pb_s = bsdf_pdf(mat_std, alb, wo_l, wi_l);
                let w_s = select(ls.pdf * ls.pdf / max(ls.pdf * ls.pdf + pb_s * pb_s, 1.0e-30), 1.0, ls.delta);
                contrib4 += w_std * f_4 * (w_s / ls.pdf);
            }
            if (p_tr > 0.0 && !smooth_diel) {
                let fp = diel_refl(mat, wo_l, wi_l, eta, ecomp);
                let w_d = select(ls.pdf * ls.pdf / max(ls.pdf * ls.pdf + fp.y * fp.y, 1.0e-30), 1.0, ls.delta);
                contrib4 += p_tr * vec4<f32>(fp.x) * (w_d / ls.pdf);
            }
            total += spec_to_rec709_fast(beta4 * contrib4 * tr_4 * ls_4) * cos_eff;
        } else {
            var contrib = vec3<f32>(0.0);
            if (w_std > 0.0) {
                let f_s = bsdf_eval(mat_std, alb, wo_l, wi_l);
                let pb_s = bsdf_pdf(mat_std, alb, wo_l, wi_l);
                let w_s = select(ls.pdf * ls.pdf / max(ls.pdf * ls.pdf + pb_s * pb_s, 1.0e-30), 1.0, ls.delta);
                contrib += w_std * f_s * (w_s / ls.pdf);
            }
            if (p_tr > 0.0 && !smooth_diel) {
                let fp = diel_refl(mat, wo_l, wi_l, eta, ecomp);
                let w_d = select(ls.pdf * ls.pdf / max(ls.pdf * ls.pdf + fp.y * fp.y, 1.0e-30), 1.0, ls.delta);
                contrib += p_tr * vec3<f32>(fp.x) * (w_d / ls.pdf);
            }
            total += contrib * tr_sh * ls.le * cos_eff;
        }
    }
    return total;
}

struct Result {
    rgb: vec3<f32>,
    hit: f32,
    clipped: bool,
}

// Deferred secondary path continuation queued from a primary hit so `trace_bounce` has a single
// call site in `radiance` (avoids 11x inlining blow-up in SPIR-V / NIR / LLVM shader compilers).
struct BounceJob {
    o: vec3<f32>,
    d: vec3<f32>,
    beta: vec3<f32>,
    eta_scale: f32,
    medium: vec3<f32>,
    prev_delta: bool,
    prev_pdf: f32,
    diffuse_depth: u32,
}

// The volume/foreground in front of the surface (or of the background) over a sample: display-referred radiance `l`
// and its transmittance `tr`.
fn vol_composite(r: Result, l: vec3<f32>, tr: f32) -> Result {
    var o = r;
    o.rgb = l + tr * r.rgb;
    o.hit = (1.0 - tr) + tr * r.hit;
    return o;
}

// Traces a secondary path continuation (starting from bounce >= 1) and returns scene-referred radiance.
fn trace_bounce(
    px: vec2<u32>,
    sidx: u32,
    o_in: vec3<f32>,
    d_in: vec3<f32>,
    beta_in: vec3<f32>,
    eta_scale_in: f32,
    medium_in: vec3<f32>,
    prev_delta_in: bool,
    prev_pdf_in: f32,
    prev_ns_in: vec3<f32>,
    diffuse_depth_in: u32,
    bounce_in: u32,
    passed_trans_in: bool,
    rays: ptr<function, u32>,
) -> vec3<f32> {
    let seed = F.cfg.z;
    let max_depth = F.cfg.x;
    let max_bounces = select(max_depth, max_depth + 6u, max_depth < 16u);
    let data_faithful = flag(FLAG_DATA_FAITHFUL);
    let flat_mode = flag(FLAG_FLAT);
    var o = o_in;
    var d = d_in;
    var beta = beta_in;
    var beta4 = vec4<f32>(1.0);
    if (SPEC_ON) {
        beta4 = spec_rgb_fast(beta_in);
    }
    var eta_scale = eta_scale_in;
    var medium = medium_in;
    var prev_delta = prev_delta_in;
    var prev_pdf = prev_pdf_in;
    var prev_ns = prev_ns_in;
    var diffuse_depth = diffuse_depth_in;
    var bounce = bounce_in;
    var passed_trans = passed_trans_in;
    var passes = 0u;
    var l_sum = vec3<f32>(0.0);

    loop {
        if (max3(beta) <= 0.0) {
            break;
        }
        *rays += 1u;
        let h = intersect_all(o, d, false);
        if (any(medium > vec3<f32>(0.0))) {
            if (h.kind == NONE) {
                beta = vec3<f32>(0.0);
                beta4 = vec4<f32>(0.0);
            } else {
                let att = exp(-medium * h.t);
                beta = beta * att;
                if (SPEC_ON) {
                    beta4 = beta4 * spec_rgb_fast(att);
                }
            }
            if (max3(beta) <= 0.0) {
                break;
            }
        }
        if (vol_on() && vol_secondary()) {
            let t_seg = select(h.t, BIG, h.kind == NONE);
            let vs = vol_segment(o, d, t_seg, px, sidx, bounce + 64u * passes, true, false, rays);
            l_sum += clamp_indirect(beta * (vs.le + vs.ss), bounce, data_faithful);
            beta = beta * vs.tr;
            if (max3(beta) <= 0.0) {
                break;
            }
        }
        if (h.kind == NONE) {
            if (has_env()) {
                var w = 1.0;
                if (!prev_delta) {
                    let pl = F.light.y * env_pdf(prev_ns, d);
                    w = prev_pdf * prev_pdf / max(prev_pdf * prev_pdf + pl * pl, 1.0e-30);
                }
                var env_c: vec3<f32>;
                if (SPEC_ON) {
                    env_c = spec_to_rec709_fast(beta4 * spec_rgb_fast(env_lookup(d))) * w;
                } else {
                    env_c = beta * env_lookup(d) * w;
                }
                l_sum += clamp_indirect(env_c, bounce, data_faithful);
            }
            if (has_sun() && F.sun_dir.w > 0.0 && in_sun_disc(d) && !passed_trans) {
                var w = 1.0;
                if (!prev_delta) {
                    let pl = sun_pdf();
                    w = prev_pdf * prev_pdf / max(prev_pdf * prev_pdf + pl * pl, 1.0e-30);
                }
                var sun_c: vec3<f32>;
                if (SPEC_ON) {
                    sun_c = spec_to_rec709_fast(beta4 * spec_sun_fast(F.sun_rad.rgb)) * w;
                } else {
                    sun_c = beta * F.sun_rad.rgb * w;
                }
                l_sum += clamp_indirect(sun_c, bounce, data_faithful);
            }
            break;
        }
        var s = fetch_surface(h, o, d);
        if (s.no_shadow && passes < 64u) {
            passes += 1u;
            o = offset_ray(s.p, -s.ng);
            continue;
        }
        if (dot(-d, s.ns) <= 1.0e-6) {
            s.ns = s.ng;
        }
        if (s.opacity < 1.0 && passes < 64u) {
            if (s.unlit || (s.cmap && data_faithful && flat_mode) || s.mat.kind == 2u) {
                if (s.mat.kind == 2u) {
                    var ec: vec3<f32>;
                    if (SPEC_ON) {
                        ec = spec_to_rec709_fast(beta4 * spec_rgb_fast(s.mat.emit)) * s.opacity;
                    } else {
                        ec = beta * s.opacity * s.mat.emit;
                    }
                    l_sum += clamp_indirect(ec, bounce, data_faithful);
                }
                beta = beta * (1.0 - s.opacity);
                if (SPEC_ON) {
                    beta4 = beta4 * (1.0 - s.opacity);
                }
                if (max3(beta) <= 1.0e-5) {
                    break;
                }
                passes += 1u;
                o = offset_ray(s.p, -s.ng);
                continue;
            }
        }
        if (s.mat.kind == 2u) {
            var ec: vec3<f32>;
            if (SPEC_ON) {
                ec = spec_to_rec709_fast(beta4 * spec_rgb_fast(s.mat.emit));
            } else {
                ec = beta * s.mat.emit;
            }
            l_sum += clamp_indirect(ec, bounce, data_faithful);
            break;
        }
        var alb = s.albedo;
        var mat = s.mat;
        if (s.cmap) {
            mat.kind = 0u;
            mat.spec = false;
            mat.metallic = 0.0;
            mat.trans = 0.0;
            mat.emit = vec3<f32>(0.0);
            mat.diffuse_rough = 0.0;
            mat.edge_tint = vec3<f32>(1.0);
            mat.bsdf_kind = 0u;
            if (data_faithful) {
                alb = vec3<f32>(lum(s.albedo));
            }
        }
        let can_bounce = bounce < max_bounces && !(diffuse_depth >= max_depth && (diffuse_depth > 0u || (mat.kind == 0u && mat.trans <= 0.0)));
        var did_dir = false;
        if (s.opacity < 1.0 && passes < 64u) {
            if (mat.kind == 0u && max3(mat.emit) > 0.0) {
                var ec: vec3<f32>;
                if (SPEC_ON) {
                    ec = spec_to_rec709_fast(beta4 * spec_rgb_fast(mat.emit)) * s.opacity;
                } else {
                    ec = beta * s.opacity * mat.emit;
                }
                l_sum += clamp_indirect(ec, bounce, data_faithful);
            }
            if (can_bounce && mat.kind == 0u) {
                let bs_tr = make_basis(s.ns);
                let wo_tr = to_local(bs_tr, -d);
                let nee_tr = nee_direct(px, s, bs_tr, wo_tr, alb, beta4, mat, diffuse_depth, max_depth, bounce, sidx, rays);
                if (SPEC_ON) {
                    l_sum += clamp_indirect(s.opacity * nee_tr, bounce, data_faithful);
                } else {
                    l_sum += clamp_indirect(beta * s.opacity * nee_tr, bounce, data_faithful);
                }
            }
            did_dir = true;
            let ur = rand4(px, sidx, 16u * bounce + 8u + (passes & 7u), seed).x;
            passes += 1u;
            if (ur >= s.opacity || !can_bounce) {
                if (!can_bounce) {
                    beta = beta * (1.0 - s.opacity);
                    if (SPEC_ON) {
                        beta4 = beta4 * (1.0 - s.opacity);
                    }
                }
                if (max3(beta) <= 1.0e-5) {
                    break;
                }
                o = offset_ray(s.p, -s.ng);
                continue;
            }
        }
        if (!did_dir && mat.kind == 0u && max3(mat.emit) > 0.0) {
            var ec: vec3<f32>;
            if (SPEC_ON) {
                ec = spec_to_rec709_fast(beta4 * spec_rgb_fast(mat.emit));
            } else {
                ec = beta * mat.emit;
            }
            l_sum += clamp_indirect(ec, bounce, data_faithful);
        }
        if (!can_bounce) {
            break;
        }
        let bs = make_basis(s.ns);
        let wo_l = to_local(bs, -d);
        if (!did_dir && mat.kind == 0u) {
            let nee_sum = nee_direct(px, s, bs, wo_l, alb, beta4, mat, diffuse_depth, max_depth, bounce, sidx, rays);
            if (SPEC_ON) {
                l_sum += clamp_indirect(nee_sum, bounce, data_faithful);
            } else {
                l_sum += clamp_indirect(beta * nee_sum, bounce, data_faithful);
            }
        }
        var lobe: Lobe;
        lobe.diel = false;
        lobe.eta = 1.0;
        lobe.ecomp = 1.0;
        var smooth_diel = false;
        if (mat.kind == 0u && mat.trans > 0.0) {
            let p_tr = (1.0 - mat.metallic) * mat.trans;
            let us = rand4(px, sidx, 16u * bounce + 12u, seed).x;
            if (us < p_tr) {
                lobe.diel = true;
                lobe.eta = select(1.0 / mat.ior, mat.ior, s.front);
                smooth_diel = alpha_of(mat.rough) <= 2.5e-3;
            } else {
                mat.metallic = min(mat.metallic / max(1.0 - p_tr, 1.0e-6), 1.0);
            }
        }
        if (lobe.diel && !smooth_diel) {
            lobe.ecomp = diel_albedo(mat, s.front, wo_l.z);
        }
        let u = rand4(px, sidx, 16u * bounce, seed);
        let u_bsdf = vec3<f32>(u.z, u.x, u.y);
        var wi_w: vec3<f32>;
        var new_delta = false;
        var is_refr = false;
        if (lobe.diel && smooth_diel) {
            let g = glass_sample(wo_l, s.front, mat.ior, u.x);
            if (g.wi.z < 0.0) {
                medium = vec3<f32>(0.0);
                beta = beta * alb;
                if (SPEC_ON) {
                    beta4 = beta4 * spec_rgb_fast(alb);
                }
                is_refr = true;
            }
            wi_w = to_world(bs, g.wi);
            beta = beta * g.w;
            if (SPEC_ON) {
                beta4 = beta4 * g.w;
            }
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
                is_refr = true;
            }
            wi_w = to_world(bs, ds.wi);
            beta = beta * ds.w;
            if (SPEC_ON) {
                beta4 = beta4 * spec_rgb_fast(ds.w);
            }
            eta_scale = eta_scale * ds.eta2;
            prev_pdf = ds.pdf;
            new_delta = !ds.refl;
        } else if (mat.kind == 1u) {
            let g = glass_sample(wo_l, s.front, mat.ior, u.x);
            if (g.wi.z < 0.0) {
                medium = select(vec3<f32>(0.0), hit_absorption(h), s.front);
                is_refr = true;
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
            let step_w = bsmp.f * (bsmp.wi.z / bsmp.pdf);
            beta = beta * step_w;
            if (SPEC_ON) {
                let alb_4 = spec_rgb_fast(alb);
                beta4 = beta4 * bsdf_eval_spec4(mat, alb_4, wo_l, bsmp.wi) * (bsmp.wi.z / bsmp.pdf);
            }
            prev_pdf = bsmp.pdf;
        }
        if (is_refr && diffuse_depth > 0u) {
            passed_trans = true;
        }
        if (!is_refr) {
            diffuse_depth += 1u;
        }
        prev_delta = new_delta;
        prev_ns = s.ns;
        o = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
        d = wi_w;
        bounce += 1u;
        if (bounce >= F.cfg.w) {
            let p = clamp(max3(beta) * eta_scale, 0.05, 1.0);
            if (u.w >= p) {
                break;
            }
            beta = beta / p;
            if (SPEC_ON) {
                beta4 = beta4 / p;
            }
        }
    }
    return l_sum;
}

// One path sample. Returns display-referred linear RGB (exposure applied) and coverage.
// Primary semi-transparent slices and Fresnel reflection/refraction are split/composited deterministically.
fn radiance(px: vec2<u32>, o_in: vec3<f32>, d_in: vec3<f32>, sidx: u32, rays: ptr<function, u32>) -> Result {
    var res: Result;
    res.rgb = vec3<f32>(0.0);
    res.hit = 0.0;
    res.clipped = false;
    let seed = F.cfg.z;
    let max_depth = F.cfg.x;
    let data_faithful = flag(FLAG_DATA_FAITHFUL);
    let flat_mode = flag(FLAG_FLAT);
    if (SPEC_ON) {
        spec_init_sample(spec_hero_wavelengths(rand4(px, sidx, 0x7fff0001u, seed).x));
    }
    var o = o_in;
    let d = d_in;
    var passes = 0u;
    var vf_l = vec3<f32>(0.0);
    var vf_tr = 1.0;
    var fg_l = vec3<f32>(0.0);
    var fg_tr = 1.0;
    var fg_open = true;
    var g_best_w = -1.0;
    var g_shaded_hits = 0u;

    loop {
        *rays += 1u;
        let h = intersect_all(o, d, true);
        if (vol_on()) {
            let t_seg = select(h.t, BIG, h.kind == NONE);
            let vs = vol_segment(o, d, t_seg, px, sidx, 64u * passes, true, true, rays);
            let v_rad = vs.le * select(F.light.z, 1.0, data_faithful) + vs.ss * F.light.z;
            vf_l += vf_tr * v_rad;
            vf_tr *= vs.tr;
            if (V.tf.z <= 0.0 && fg_open) {
                fg_l += fg_tr * v_rad;
                fg_tr *= vs.tr;
            } else if (V.tf.z > 0.0) {
                fg_open = false;
            }
            if (vf_tr <= 1.0e-5) {
                res.rgb = vf_l;
                res.hit = 1.0;
                g_fg_l = fg_l;
                g_fg_w = fg_tr;
                return res;
            }
        }
        if (h.kind == NONE) {
            if (F.stage2.y > 0.5) {
                var env_c: vec3<f32>;
                if (SPEC_ON) {
                    env_c = spec_to_rec709_fast(spec_rgb_fast(env_lookup(d)));
                } else {
                    env_c = env_lookup(d);
                }
                res.rgb = env_c * F.light.z;
                res.hit = 1.0;
            }
            let out = vol_composite(res, vf_l, vf_tr);
            if (g_shaded_hits > 1u || (g_shaded_hits == 1u && F.stage2.y > 0.5)) {
                g_alb = vec3<f32>(1.0);
                g_scalar = 0.0;
            }
            g_fg_l = fg_l;
            g_fg_w = max(out.hit - (1.0 - fg_tr), 0.0);
            return out;
        }
        if (h.kind == KIND_GROUND && ground_mode() == 2u) {
            let p = o + h.t * d;
            if (d.z < 0.0) {
                let sh = catcher_shadow(px, vec3<f32>(p.x, p.y, F.stage.y), sidx, rays);
                if (F.stage2.y > 0.5) {
                    var env_c: vec3<f32>;
                    if (SPEC_ON) {
                        env_c = spec_to_rec709_fast(spec_rgb_fast(env_lookup(d)));
                    } else {
                        env_c = env_lookup(d);
                    }
                    res.rgb = env_c * F.light.z * (1.0 - sh);
                    res.hit = 1.0;
                } else {
                    res.rgb = vec3<f32>(0.0);
                    res.hit = sh;
                }
            }
            let out = vol_composite(res, vf_l, vf_tr);
            g_id = -1.0;
            g_fg_l = fg_l;
            g_fg_w = 0.0;
            return out;
        }
        var s = fetch_surface(h, o, d);
        if (dot(-d, s.ns) <= 1.0e-6) {
            s.ns = s.ng;
        }
        let op = clamp(s.opacity, 0.0, 1.0);
        if (op <= 0.0 && passes < 64u) {
            passes += 1u;
            o = offset_ray(s.p, -s.ng);
            continue;
        }
        let is_unlit_or_flat = s.unlit || (s.cmap && data_faithful && flat_mode);
        let is_emissive = s.mat.kind == 2u;
        let opaque_hit = op >= 0.9999 || passes >= 64u;
        if (is_unlit_or_flat || is_emissive) {
            let layer_rgb = select(s.albedo, s.mat.emit * F.light.z, is_emissive);
            if (!opaque_hit) {
                vf_l += vf_tr * op * layer_rgb;
                vf_tr *= (1.0 - op);
                if (fg_open) {
                    fg_l += fg_tr * op * layer_rgb;
                    fg_tr *= (1.0 - op);
                }
                if (vf_tr <= 1.0e-5) {
                    res.rgb = vf_l;
                    res.hit = 1.0;
                    g_fg_l = fg_l;
                    g_fg_w = fg_tr;
                    return res;
                }
                passes += 1u;
                o = offset_ray(s.p, -s.ng);
                continue;
            }
            g_shaded_hits += 1u;
            if (vf_tr >= 1.0e-3 && vf_tr > g_best_w) {
                g_best_w = vf_tr;
                g_pos = s.p;
                g_val = s.val;
                g_nrm = s.ns;
                g_id = f32((h.kind << 21u) | ((s.obj_id & 0x3ffu) << 11u) | (s.mat_id & 0x7ffu));
                g_alb = select(vec3<f32>(1.0), s.albedo, s.mat.kind == 0u);
                g_scalar = select(0.0, 1.0, s.cmap && data_faithful);
            }
            res.rgb = layer_rgb;
            res.hit = 1.0;
            let out = vol_composite(res, vf_l, vf_tr);
            if (g_shaded_hits > 1u) {
                g_alb = vec3<f32>(1.0);
                g_scalar = 0.0;
            }
            g_fg_l = fg_l;
            g_fg_w = max(out.hit - (1.0 - fg_tr), 0.0);
            return out;
        }

        // Shaded surface (Standard or Glass)
        fg_open = false;
        var alb = s.albedo;
        var mat = s.mat;
        let prim_cmap = s.cmap && data_faithful;
        if (s.cmap) {
            mat.kind = 0u;
            mat.spec = false;
            mat.metallic = 0.0;
            mat.trans = 0.0;
            mat.emit = vec3<f32>(0.0);
            mat.diffuse_rough = 0.0;
            mat.edge_tint = vec3<f32>(1.0);
            mat.bsdf_kind = 0u;
            if (data_faithful) {
                alb = vec3<f32>(1.0);
            }
        }
        let w_layer = select(vf_tr * op, vf_tr, opaque_hit);
        g_shaded_hits += 1u;
        let is_smooth_refr = (mat.kind == 1u) || (mat.kind == 0u && mat.trans > 0.0 && alpha_of(mat.rough) <= 2.5e-3);
        if (vf_tr >= 1.0e-3 && w_layer > g_best_w) {
            g_best_w = w_layer;
            g_pos = s.p;
            g_val = s.val;
            g_nrm = s.ns;
            g_id = f32((h.kind << 21u) | ((s.obj_id & 0x3ffu) << 11u) | (s.mat_id & 0x7ffu));
            if (mat.kind == 1u || (mat.kind == 0u && mat.trans > 0.0)) {
                g_alb = vec3<f32>(1.0);
                g_scalar = select(0.0, -1.0, is_smooth_refr);
            } else {
                g_alb = s.albedo;
                g_scalar = select(0.0, 1.0, prim_cmap);
            }
        }

        let bs = make_basis(s.ns);
        let wo_l = to_local(bs, -d);
        var l_sum = vec3<f32>(0.0);
        if (mat.kind == 0u && max3(mat.emit) > 0.0) {
            l_sum += mat.emit;
        }
        if (mat.kind == 0u) {
            l_sum += nee_direct(px, s, bs, wo_l, alb, vec4<f32>(1.0), mat, 0u, max_depth, 0u, sidx, rays);
        }

        let u = rand4(px, sidx, 64u * passes, seed);
        var b_jobs: array<BounceJob, 3>;
        var n_jobs = 0u;
        if (!opaque_hit) {
            // Semi-transparent shaded layer (e.g., shaded cut slice / isosurface / translucent CAD):
            // direct illumination is deterministic; indirect bounce is traced for significant layers.
            if (mat.kind == 0u && (passes < 4u || w_layer >= 0.02)) {
                var mat_b = mat;
                var do_diel = false;
                if (mat.trans > 0.0) {
                    let p_tr = (1.0 - mat.metallic) * mat.trans;
                    if (u.z < p_tr) {
                        do_diel = true;
                    } else {
                        mat_b.metallic = min(mat.metallic / max(1.0 - p_tr, 1.0e-6), 1.0);
                    }
                }
                if (do_diel && is_smooth_refr) {
                    let g = glass_sample(wo_l, s.front, mat.ior, u.x);
                    let wi_w = to_world(bs, g.wi);
                    let o_b = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                    let b_col = select(vec3<f32>(1.0), alb, g.wi.z < 0.0) * g.w;
                    b_jobs[n_jobs] = BounceJob(o_b, wi_w, b_col, g.eta2, vec3<f32>(0.0), true, 1.0, 0u);
                    n_jobs += 1u;
                } else if (do_diel) {
                    let eta = select(1.0 / mat.ior, mat.ior, s.front);
                    let ecomp = diel_albedo(mat, s.front, wo_l.z);
                    let ds = diel_sample(mat, alb, wo_l, eta, ecomp, vec3<f32>(u.z, u.x, u.y));
                    if (ds.ok) {
                        let wi_w = to_world(bs, ds.wi);
                        let o_b = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                        b_jobs[n_jobs] = BounceJob(o_b, wi_w, ds.w, ds.eta2, vec3<f32>(0.0), !ds.refl, ds.pdf, select(0u, 1u, ds.refl));
                        n_jobs += 1u;
                    }
                } else {
                    let bsmp = bsdf_sample(mat_b, alb, wo_l, vec3<f32>(u.z, u.x, u.y));
                    if (bsmp.ok) {
                        let wi_w = to_world(bs, bsmp.wi);
                        let o_b = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                        b_jobs[n_jobs] = BounceJob(o_b, wi_w, bsmp.f * (bsmp.wi.z / bsmp.pdf), 1.0, vec3<f32>(0.0), false, bsmp.pdf, 1u);
                        n_jobs += 1u;
                    }
                }
            }
        } else if (mat.kind == 1u) {
            // Opaque or fully covering (op == 1) primary surface: split reflection/refraction & transmissive lobes at depth == 0.
            let eta = select(1.0 / mat.ior, mat.ior, s.front);
            let ci = max(wo_l.z, 1.0e-6);
            let fr = fresnel_dielectric(ci, eta);
            if (fr > 1.0e-6) {
                let d_r = to_world(bs, vec3<f32>(-wo_l.x, -wo_l.y, wo_l.z));
                let o_r = offset_ray(s.p, select(-s.ng, s.ng, dot(d_r, s.ng) > 0.0));
                b_jobs[n_jobs] = BounceJob(o_r, d_r, vec3<f32>(fr), 1.0, vec3<f32>(0.0), true, 1.0, 0u);
                n_jobs += 1u;
            }
            if (1.0 - fr > 1.0e-6) {
                let st2 = (1.0 - ci * ci) / (eta * eta);
                if (st2 < 1.0) {
                    let ct = sqrt(max(1.0 - st2, 0.0));
                    let d_t = to_world(bs, vec3<f32>(-wo_l.x / eta, -wo_l.y / eta, -ct));
                    let o_t = offset_ray(s.p, select(-s.ng, s.ng, dot(d_t, s.ng) > 0.0));
                    let med = select(vec3<f32>(0.0), hit_absorption(h), s.front);
                    b_jobs[n_jobs] = BounceJob(o_t, d_t, vec3<f32>((1.0 - fr) / (eta * eta)), eta * eta, med, true, 1.0, 0u);
                    n_jobs += 1u;
                }
            }
        } else if (mat.trans > 0.0) {
            let p_tr = (1.0 - mat.metallic) * mat.trans;
            let w_std = 1.0 - p_tr;
            if (w_std > 1.0e-6) {
                var mat_std = mat;
                mat_std.metallic = min(mat.metallic / max(1.0 - p_tr, 1.0e-6), 1.0);
                let bsmp = bsdf_sample(mat_std, alb, wo_l, vec3<f32>(u.z, u.x, u.y));
                if (bsmp.ok) {
                    let wi_w = to_world(bs, bsmp.wi);
                    let o_s = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                    b_jobs[n_jobs] = BounceJob(o_s, wi_w, w_std * bsmp.f * (bsmp.wi.z / bsmp.pdf), 1.0, vec3<f32>(0.0), false, bsmp.pdf, 1u);
                    n_jobs += 1u;
                }
            }
            if (p_tr > 1.0e-6) {
                let eta = select(1.0 / mat.ior, mat.ior, s.front);
                if (is_smooth_refr) {
                    let ci = max(wo_l.z, 1.0e-6);
                    let fr = fresnel_dielectric(ci, eta);
                    if (fr > 1.0e-6) {
                        let d_r = to_world(bs, vec3<f32>(-wo_l.x, -wo_l.y, wo_l.z));
                        let o_r = offset_ray(s.p, select(-s.ng, s.ng, dot(d_r, s.ng) > 0.0));
                        b_jobs[n_jobs] = BounceJob(o_r, d_r, vec3<f32>(p_tr * fr), 1.0, vec3<f32>(0.0), true, 1.0, 0u);
                        n_jobs += 1u;
                    }
                    if (1.0 - fr > 1.0e-6) {
                        let st2 = (1.0 - ci * ci) / (eta * eta);
                        if (st2 < 1.0) {
                            let ct = sqrt(max(1.0 - st2, 0.0));
                            let d_t = to_world(bs, vec3<f32>(-wo_l.x / eta, -wo_l.y / eta, -ct));
                            let o_t = offset_ray(s.p, select(-s.ng, s.ng, dot(d_t, s.ng) > 0.0));
                            b_jobs[n_jobs] = BounceJob(o_t, d_t, alb * (p_tr * (1.0 - fr) / (eta * eta)), eta * eta, vec3<f32>(0.0), true, 1.0, 0u);
                            n_jobs += 1u;
                        }
                    }
                } else {
                    let a = alpha_of(mat.rough);
                    let ecomp = diel_albedo(mat, s.front, wo_l.z);
                    let wm = sample_vndf(wo_l, a, u.xy);
                    let c = dot(wo_l, wm);
                    if (c > 0.0 && wo_l.z > 0.0) {
                        let fr = fresnel_dielectric(min(c, 1.0), eta);
                        let lo = ggx_lambda(wo_l.z, a);
                        let g1 = 1.0 / (1.0 + lo);
                        let dwo = g1 * ggx_d(wm.z, a) / wo_l.z;
                        let wi_r = 2.0 * c * wm - wo_l;
                        if (wi_r.z > 0.0 && fr > 1.0e-6) {
                            let wi_w = to_world(bs, wi_r);
                            let o_r = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                            let w_r = p_tr * fr * (1.0 + lo) / (1.0 + lo + ggx_lambda(wi_r.z, a)) / ecomp;
                            let pdf_r = dwo * 0.25 * fr;
                            b_jobs[n_jobs] = BounceJob(o_r, wi_w, vec3<f32>(w_r), 1.0, vec3<f32>(0.0), false, pdf_r, 1u);
                            n_jobs += 1u;
                        }
                        let st2 = (1.0 - c * c) / (eta * eta);
                        if (st2 < 1.0 && (1.0 - fr) > 1.0e-6) {
                            let ct = sqrt(1.0 - st2);
                            let wi_t = -wo_l / eta + (c / eta - ct) * wm;
                            if (wi_t.z < 0.0) {
                                let wi_w = to_world(bs, wi_t);
                                let o_t = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                                let g2_g1 = (1.0 + lo) / (1.0 + lo + ggx_lambda(max(-wi_t.z, 1.0e-7), a));
                                let w_t = alb * (p_tr * (1.0 - fr) * g2_g1 / (ecomp * eta * eta));
                                b_jobs[n_jobs] = BounceJob(o_t, wi_w, w_t, eta * eta, vec3<f32>(0.0), true, 1.0, 0u);
                                n_jobs += 1u;
                            }
                        }
                    }
                }
            }
        } else {
            let bsmp = bsdf_sample(mat, alb, wo_l, vec3<f32>(u.z, u.x, u.y));
            if (bsmp.ok) {
                let wi_w = to_world(bs, bsmp.wi);
                let o_b = offset_ray(s.p, select(-s.ng, s.ng, dot(wi_w, s.ng) > 0.0));
                b_jobs[n_jobs] = BounceJob(o_b, wi_w, bsmp.f * (bsmp.wi.z / bsmp.pdf), 1.0, vec3<f32>(0.0), false, bsmp.pdf, 1u);
                n_jobs += 1u;
            }
        }

        for (var ji = 0u; ji < n_jobs; ji++) {
            let jb = b_jobs[ji];
            l_sum += trace_bounce(px, sidx, jb.o, jb.d, jb.beta, jb.eta_scale, jb.medium, jb.prev_delta, jb.prev_pdf, s.ns, jb.diffuse_depth, 1u, false, rays);
        }

        if (!opaque_hit) {
            var layer_rgb = l_sum * F.light.z;
            if (prim_cmap) {
                let s_val = F.light.z * lum(l_sum);
                res.clipped = res.clipped || (s_val > F.light.w);
                layer_rgb = s.albedo * min(s_val, F.light.w);
            }
            vf_l += vf_tr * op * layer_rgb;
            vf_tr *= (1.0 - op);
            if (vf_tr <= 1.0e-5) {
                res.rgb = vf_l;
                res.hit = 1.0;
                if (g_shaded_hits > 1u) {
                    g_alb = vec3<f32>(1.0);
                    g_scalar = 0.0;
                }
                g_fg_l = fg_l;
                g_fg_w = fg_tr;
                return res;
            }
            passes += 1u;
            o = offset_ray(s.p, -s.ng);
            continue;
        }

        var rgb = l_sum * F.light.z;
        if (prim_cmap) {
            let s_val = F.light.z * lum(l_sum);
            res.clipped = res.clipped || (s_val > F.light.w);
            rgb = s.albedo * min(s_val, F.light.w);
        }
        res.rgb = rgb;
        res.hit = 1.0;
        break;
    }
    let out = vol_composite(res, vf_l, vf_tr);
    if (g_shaded_hits > 1u) {
        g_alb = vec3<f32>(1.0);
        g_scalar = 0.0;
    }
    g_fg_l = fg_l;
    g_fg_w = max(out.hit - (1.0 - fg_tr), 0.0);
    return out;
}

var<workgroup> wg_rays: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn pt_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let px = vec2<u32>(T.rect.x + gid.x, T.rect.y + gid.y);
    let in_bounds = (gid.x < T.rect.z) && (gid.y < T.rect.w) && (px.x < F.img.x) && (px.y < F.img.y);
    var rays = 0u;
    var bad = 0u;
    var clipped = false;
    if (in_bounds) {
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
        g_id = -1.0;
        g_fg_l = vec3<f32>(0.0);
        g_fg_w = 0.0;
        var r = radiance(px, o, d, sidx, &rays);
        if (is_bad(r.rgb.x) || is_bad(r.rgb.y) || is_bad(r.rgb.z)) {
            r.rgb = vec3<f32>(0.0);
            bad = 1u;
        }
        clipped = r.clipped;
        let idx = px.y * F.img.x + px.x;
        if (flag(FLAG_LIVE)) {
            if (T.smp.y == 1u) {
                rayio[4u * idx] = vec4<f32>(g_pos, g_val);
                rayio[4u * idx + 1u] = vec4<f32>(g_nrm, g_id);
                rayio[4u * idx + 2u] = vec4<f32>(g_alb, g_scalar);
                rayio[4u * idx + 3u] = vec4<f32>(g_fg_l, g_fg_w);
            } else {
                rayio[4u * idx + 3u] = rayio[4u * idx + 3u] + vec4<f32>(g_fg_l, g_fg_w);
            }
        }
        accum[idx] = accum[idx] + vec4<f32>(r.rgb, r.hit);
    }
    if (lid == 0u) {
        atomicStore(&wg_rays, 0u);
    }
    workgroupBarrier();
    if (!flag(FLAG_LIVE)) {
        if (rays != 0u) {
            atomicAdd(&wg_rays, rays);
        }
        if (bad != 0u) {
            atomicAdd(&counters[2], 1u);
        }
        if (clipped) {
            atomicAdd(&counters[3], 1u);
        }
    }
    workgroupBarrier();
    if (!flag(FLAG_LIVE) && lid == 0u) {
        let wr = atomicLoad(&wg_rays);
        if (wr != 0u) {
            atomicAdd(&counters[0], wr);
        }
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
