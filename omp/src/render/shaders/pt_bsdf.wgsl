// Material model: GGX with height-correlated Smith G2 (Heitz 2014) and spherical-cap VNDF sampling (Dupuy & Benyoub 2023),
// Lambert, Fresnel-Schlick, multiple-scattering compensation (Turquin for the metal lobe, Kulla-Conty for the dielectric
// base) from 32 x 32 tables, and the smooth dielectric. Directions are in the local frame (shading normal = +z) and
// point away from the surface.

// ---------------------------------------------------------------------------------------------------- GGX terms

fn alpha_of(r: f32) -> f32 {
    return max(r * r, 2.0e-3); // the same remap as the tables (render/pt_scene.rs: alpha_of)
}

fn ggx_d(nh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn ggx_lambda(z: f32, a: f32) -> f32 {
    let z2 = z * z;
    return 0.5 * (sqrt(a * a * (1.0 - z2) + z2) / z - 1.0);
}

fn ggx_g1(z: f32, a: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(z, a));
}

// Height-correlated Smith G2 divided by (4 cos_o cos_i) (Heitz 2014).
fn ggx_v(zo: f32, zi: f32, a: f32) -> f32 {
    let a2 = a * a;
    let go = zi * sqrt(zo * zo * (1.0 - a2) + a2);
    let gi = zo * sqrt(zi * zi * (1.0 - a2) + a2);
    return 0.5 / (go + gi);
}

fn fresnel_schlick(f0: vec3<f32>, c: f32) -> vec3<f32> {
    let m = 1.0 - clamp(c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

// F82-tint conductor Fresnel (Kutz, Kulla & Conty 2017 / OpenPBR): anchors at mu82 = 1/7 with multiplicative
// edge tint; reduces identically to Fresnel-Schlick when edge_tint == 1.
const F82_MU82: f32 = 0.14285714285714285; // 1 / 7
const F82_INV_DENOM: f32 = 17.651384602194788; // 7^7 / 6^6

fn fresnel_f82(f0: vec3<f32>, tint: vec3<f32>, c: f32) -> vec3<f32> {
    let fsch = fresnel_schlick(f0, c);
    if (all(tint >= vec3<f32>(0.999999))) {
        return fsch;
    }
    let cc = clamp(c, 0.0, 1.0);
    let b = fresnel_schlick(f0, F82_MU82) * (vec3<f32>(1.0) - tint) * F82_INV_DENOM;
    let m = 1.0 - cc;
    let m2 = m * m;
    return max(fsch - b * cc * (m2 * m2 * m2), vec3<f32>(0.0));
}

fn f82_avg(f0: vec3<f32>, tint: vec3<f32>) -> vec3<f32> {
    if (all(tint >= vec3<f32>(0.999999))) {
        return f0;
    }
    let b = fresnel_schlick(f0, F82_MU82) * (vec3<f32>(1.0) - tint) * F82_INV_DENOM;
    return max(f0 - b / 126.0, vec3<f32>(0.0));
}

// EON energy-conserving rough diffuse BRDF (Portsmouth, Kutz & Hill 2024/2025, JCGT 14(1), Apache-2.0):
// reduces identically to Lambert (alb * INV_PI) when r <= 0.
const C1_FON: f32 = 0.287793403; // 0.5 - 2 / (3 * PI)
const C2_FON: f32 = 0.072493802; // 2 / 3 - 28 / (15 * PI)

fn eon_albedo(mu: f32, r: f32) -> f32 {
    let mc = 1.0 - clamp(mu, 0.0, 1.0);
    let g_pi = mc * (0.0571085289 + mc * (0.491881867 + mc * (-0.332181442 + mc * 0.0714429953)));
    return (1.0 + r * g_pi) / (1.0 + C1_FON * r);
}

fn diffuse_eon(alb: vec3<f32>, r: f32, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    if (r <= 0.0) {
        return alb * INV_PI;
    }
    let s = wi.x * wo.x + wi.y * wo.y;
    let s_over_t = select(s, s / max(wi.z, wo.z), s > 0.0);
    let af = 1.0 / (1.0 + C1_FON * r);
    let f_ss = af * (1.0 + r * s_over_t);
    let efo = eon_albedo(wo.z, r);
    let efi = eon_albedo(wi.z, r);
    let avg_ef = af * (1.0 + C2_FON * r);
    let f_ms = ((1.0 - efi) * (1.0 - efo)) / max(1.0 - avg_ef, 1.0e-4);
    return alb * (INV_PI * (f_ss + f_ms));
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

// Visible-normal sampling of isotropic GGX by spherical caps (Dupuy & Benyoub 2023); wo.z > 0.
fn sample_vndf(wo: vec3<f32>, a: f32, u: vec2<f32>) -> vec3<f32> {
    let ws = normalize(vec3<f32>(wo.xy * a, wo.z));
    let phi = 2.0 * PI * u.x;
    let z = fma(1.0 - u.y, 1.0 + ws.z, -ws.z);
    let s = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let c = vec3<f32>(s * cos(phi), s * sin(phi), z);
    let h = c + ws;
    return normalize(vec3<f32>(h.xy * a, h.z));
}

// ---------------------------------------------------------------------------------------------------- tables

// Bilinear lookup in a TABLE_N x TABLE_N table: rows are the perceptual roughness, columns cos(theta).
fn tab2(off: u32, mu: f32, r: f32) -> f32 {
    let nn = f32(TABLE_N - 1u);
    let x = clamp(mu, 0.0, 1.0) * nn;
    let y = clamp(r, 0.0, 1.0) * nn;
    let x0 = min(u32(floor(x)), TABLE_N - 2u);
    let y0 = min(u32(floor(y)), TABLE_N - 2u);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let i00 = off + y0 * TABLE_N + x0;
    let t00 = data[i00];
    let t10 = data[i00 + 1u];
    let t01 = data[i00 + TABLE_N];
    let t11 = data[i00 + TABLE_N + 1u];
    return mix(mix(t00, t10, fx), mix(t01, t11, fx), fy);
}

fn e1_of(mu: f32, r: f32) -> f32 {
    return max(tab2(F.offs0.z, mu, r), 1.0e-3);
}

fn ed_of(mu: f32, r: f32) -> f32 {
    return tab2(F.offs0.w, mu, r);
}

fn ebar_of(r: f32) -> f32 {
    let x = clamp(r, 0.0, 1.0) * f32(TABLE_N - 1u);
    let i = min(u32(floor(x)), TABLE_N - 2u);
    return mix(data[F.offs1.x + i], data[F.offs1.x + i + 1u], x - f32(i));
}

// ---------------------------------------------------------------------------------------------------- standard material

fn no_comp() -> bool {
    return (F.cfg.y & FLAG_NO_COMP) != 0u;
}

// Probability of choosing the GGX lobe (the rest is the diffuse lobe): the share of the specular directional albedo s = metallic + (1 - metallic) E_d in s plus the
// diffuse reflectance q.
fn spec_prob(m: Mat, alb: vec3<f32>, mu: f32) -> f32 {
    let ed = ed_of(mu, m.rough);
    let s = m.metallic + (1.0 - m.metallic) * ed;
    let q = (1.0 - m.metallic) * (1.0 - ed) * lum(alb);
    return select(1.0, s / (s + q), s + q > 0.0);
}

// BSDF value f (without the cosine) for wo, wi in the local frame.
fn bsdf_eval(m: Mat, alb: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return vec3<f32>(0.0);
    }
    if (!m.spec) {
        return diffuse_eon(alb, m.diffuse_rough, wo, wi);
    }
    let a = alpha_of(m.rough);
    let h = normalize(wo + wi);
    let ch = max(dot(wo, h), 0.0);
    let dv = ggx_d(h.z, a) * ggx_v(wo.z, wi.z, a);
    var f_m = vec3<f32>(0.0);
    if (m.metallic > 0.0) {
        var comp = vec3<f32>(1.0);
        if (!no_comp()) {
            let e1 = e1_of(wo.z, m.rough);
            comp = vec3<f32>(1.0) + f82_avg(alb, m.edge_tint) * ((1.0 - e1) / e1);
        }
        f_m = fresnel_f82(alb, m.edge_tint, ch) * dv * comp;
    }
    var f_d = vec3<f32>(0.0);
    if (m.metallic < 1.0) {
        let spec = fresnel_schlick(vec3<f32>(0.04), ch) * dv;
        let diff_base = diffuse_eon(alb, m.diffuse_rough, wo, wi);
        var diffuse: vec3<f32>;
        if (no_comp()) {
            diffuse = diff_base * (vec3<f32>(1.0) - fresnel_schlick(vec3<f32>(0.04), ch));
        } else {
            let edo = ed_of(wo.z, m.rough);
            let edi = ed_of(wi.z, m.rough);
            diffuse = diff_base * ((1.0 - edo) * (1.0 - edi) / (1.0 - ebar_of(m.rough)));
        }
        f_d = spec + diffuse;
    }
    return m.metallic * f_m + (1.0 - m.metallic) * f_d;
}

// Solid-angle density of choosing wi in bsdf_sample.
fn bsdf_pdf(m: Mat, alb: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return 0.0;
    }
    if (!m.spec) {
        return wi.z * INV_PI;
    }
    let a = alpha_of(m.rough);
    let h = normalize(wo + wi);
    let ps = spec_prob(m, alb, wo.z);
    let p_spec = ggx_g1(wo.z, a) * ggx_d(h.z, a) / (4.0 * wo.z);
    return ps * p_spec + (1.0 - ps) * wi.z * INV_PI;
}

struct BSample {
    wi: vec3<f32>,
    f: vec3<f32>,
    pdf: f32,
    ok: bool,
}

fn bsdf_sample(m: Mat, alb: vec3<f32>, wo: vec3<f32>, u: vec3<f32>) -> BSample {
    var s: BSample;
    s.ok = false;
    s.pdf = 0.0;
    s.f = vec3<f32>(0.0);
    s.wi = vec3<f32>(0.0, 0.0, 1.0);
    if (wo.z <= 0.0) {
        return s;
    }
    var wi: vec3<f32>;
    if (!m.spec) {
        wi = cosine_hemisphere(u.yz);
    } else {
        let ps = spec_prob(m, alb, wo.z);
        if (u.x < ps) {
            let h = sample_vndf(wo, alpha_of(m.rough), u.yz);
            wi = 2.0 * dot(wo, h) * h - wo;
        } else {
            wi = cosine_hemisphere(u.yz);
        }
    }
    if (wi.z <= 0.0) {
        return s;
    }
    s.wi = wi;
    s.pdf = bsdf_pdf(m, alb, wo, wi);
    s.f = bsdf_eval(m, alb, wo, wi);
    s.ok = s.pdf > 0.0;
    return s;
}

// ---------------------------------------------------------------------------------------------------- smooth dielectric (5.4)

struct GlassS {
    wi: vec3<f32>,  // local frame
    w: f32,         // factor on the throughput
    eta2: f32,      // factor on eta_scale
}

// wo.z > 0 (the frame faces the incoming ray); `front`: the ray arrives from the outside of the body.
fn glass_sample(wo: vec3<f32>, front: bool, ior: f32, u: f32) -> GlassS {
    var g: GlassS;
    let eta = select(1.0 / ior, ior, front);
    let ci = max(wo.z, 1.0e-6);
    let fr = fresnel_dielectric(ci, eta);
    if (u < fr) {
        g.wi = vec3<f32>(-wo.x, -wo.y, wo.z);
        g.w = 1.0;
        g.eta2 = 1.0;
    } else {
        let st2 = (1.0 - ci * ci) / (eta * eta);
        let ct = sqrt(max(1.0 - st2, 0.0));
        g.wi = vec3<f32>(-wo.x / eta, -wo.y / eta, -ct);
        g.w = 1.0 / (eta * eta);
        g.eta2 = eta * eta;
    }
    return g;
}

// ---------------------------------------------------------------------------------------------------- rough dielectric (5.4, 19.2)

// Rough dielectric interface of a transmissive standard material (Walter et al. 2007; PBRT 4e Sec. 9.7): GGX with height-correlated
// Smith G2 and visible-normal sampling, exact Fresnel at the microfacet, reflection or refraction chosen with probability F. wo.z > 0
// (the frame faces the incoming ray); eta = n_transmitted / n_incident. The single-scattering lobe loses energy at high roughness;
// the throughput is divided by its directional albedo E(mu_o) (per-material tables of pt_scene::dielectric_albedo, one per side),
// so that every interface conserves energy (the glass furnace returns 1). The refracted light is tinted by the base color (glTF
// KHR_materials_transmission) and carries the radiance factor 1 / eta^2.

// Directional albedo of the material's single-scattering interface on the side the ray arrives from (1 without a table).
fn diel_albedo(m: Mat, front: bool, mu: f32) -> f32 {
    if (m.dtab < 0 || no_comp()) {
        return 1.0;
    }
    let off = u32(m.dtab) + select(32u, 0u, front);
    let x = clamp(mu, 0.0, 1.0) * 31.0;
    let i = min(u32(floor(x)), 30u);
    return max(mix(data[off + i], data[off + i + 1u], x - f32(i)), 1.0e-3);
}

struct DielS {
    wi: vec3<f32>,
    w: vec3<f32>,    // f |cos| / pdf, with the compensation, the tint and 1 / eta^2
    pdf: f32,
    refl: bool,
    eta2: f32,       // factor on eta_scale
    ok: bool,
}

fn diel_sample(m: Mat, alb: vec3<f32>, wo: vec3<f32>, eta: f32, ecomp: f32, u: vec3<f32>) -> DielS {
    var r: DielS;
    r.ok = false;
    r.refl = true;
    r.pdf = 0.0;
    r.w = vec3<f32>(0.0);
    r.eta2 = 1.0;
    r.wi = vec3<f32>(0.0, 0.0, 1.0);
    if (wo.z <= 0.0) {
        return r;
    }
    let a = alpha_of(m.rough);
    let wm = sample_vndf(wo, a, u.yz);
    let c = dot(wo, wm);
    if (c <= 0.0) {
        return r;
    }
    let fr = fresnel_dielectric(min(c, 1.0), eta);
    let lo = ggx_lambda(wo.z, a);
    let g1 = 1.0 / (1.0 + lo);
    let dwo = g1 * ggx_d(wm.z, a) / wo.z; // D_wo(wm) / (wo . wm)
    if (u.x < fr) {
        let wi = 2.0 * c * wm - wo;
        if (wi.z <= 0.0) {
            return r;
        }
        r.wi = wi;
        r.w = vec3<f32>((1.0 + lo) / (1.0 + lo + ggx_lambda(wi.z, a)) / ecomp);
        r.pdf = dwo * 0.25 * fr;
    } else {
        let st2 = (1.0 - c * c) / (eta * eta);
        if (st2 >= 1.0) {
            return r;
        }
        let ct = sqrt(1.0 - st2);
        let wi = -wo / eta + (c / eta - ct) * wm;
        if (wi.z >= 0.0) {
            return r;
        }
        r.wi = wi;
        r.refl = false;
        let g2_g1 = (1.0 + lo) / (1.0 + lo + ggx_lambda(max(-wi.z, 1.0e-7), a));
        r.w = alb * (g2_g1 / (ecomp * eta * eta));
        r.eta2 = eta * eta;
        let cwi = dot(wi, wm);
        let den = cwi + c / eta;
        r.pdf = dwo * c * abs(cwi) / max(den * den, 1.0e-30) * (1.0 - fr);
    }
    r.ok = r.pdf > 0.0;
    return r;
}

// Reflection part of the rough dielectric for light sampling (wo.z, wi.z > 0): x = f (without the cosine, compensated), y = the
// density diel_sample gives wi.
fn diel_refl(m: Mat, wo: vec3<f32>, wi: vec3<f32>, eta: f32, ecomp: f32) -> vec2<f32> {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return vec2<f32>(0.0);
    }
    let a = alpha_of(m.rough);
    let wm = normalize(wo + wi);
    let c = dot(wo, wm);
    if (c <= 0.0) {
        return vec2<f32>(0.0);
    }
    let fr = fresnel_dielectric(min(c, 1.0), eta);
    let dd = ggx_d(wm.z, a);
    let f = dd * ggx_v(wo.z, wi.z, a) * fr / ecomp;
    let pdf = ggx_g1(wo.z, a) * dd / (4.0 * wo.z) * fr;
    return vec2<f32>(f, pdf);
}
