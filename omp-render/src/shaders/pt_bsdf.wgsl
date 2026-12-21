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

// ---------------------------------------------------------------------------------------------------- Hapke (2012) IMSA BRDF

// Hapke (2002, 2012 Eq. 8.57) analytic Chandrasekhar H-function approximation.
fn hapke_h(x_in: f32, w: f32) -> f32 {
    let x = max(x_in, 1.0e-6);
    let gamma = sqrt(max(1.0 - w, 0.0));
    let r0 = (1.0 - gamma) / (1.0 + gamma);
    let t = r0 + 0.5 * (1.0 - 2.0 * r0 * x) * log((1.0 + x) / x);
    return 1.0 / max(1.0 - w * x * t, 1.0e-4);
}

fn hapke_e1(mu: f32, sin_a: f32, cot_t: f32) -> f32 {
    if (sin_a < 1.0e-5) {
        return 0.0;
    }
    let arg = (2.0 * INV_PI) * cot_t * (mu / sin_a);
    return select(exp(-arg), 0.0, arg > 80.0);
}

fn hapke_e2(mu: f32, sin_a: f32, cot_t: f32) -> f32 {
    if (sin_a < 1.0e-5) {
        return 0.0;
    }
    let u = cot_t * (mu / sin_a);
    let arg = INV_PI * u * u;
    return select(exp(-arg), 0.0, arg > 80.0);
}

// Pure Hapke (2012) / Sato et al. (2014) IMSA BRDF f_r [sr^-1] for one single-scattering albedo w
// (does NOT multiply by wi.z = cos_i; caller multiplies by cos_i).
// Exact Helmholtz reciprocity f_r(wo, wi) == f_r(wi, wo).
fn hapke_eval_scalar(m: Mat, w_in: f32, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if (wo.z <= 1.0e-6 || wi.z <= 1.0e-6) {
        return 0.0;
    }
    let w = clamp(w_in, 0.0, 0.9999);
    let b = clamp(m.hapke0.y, 0.0, 0.999);
    let c = clamp(m.hapke0.z, -1.0, 1.0);
    let b_s0 = max(m.hapke0.w, 0.0);
    let h_s = max(m.hapke1.x, 1.0e-4);
    let b_c0 = max(m.hapke1.y, 0.0);
    let h_c = max(m.hapke1.z, 1.0e-4);
    let theta_p = clamp(m.hapke1.w, 0.0, 1.3962634); // <= 80 deg
    let k_phi = max(m.hapke_k, 1.0);

    let mu = wo.z;
    let mu0 = wi.z;
    let cos_g = clamp(dot(wo, wi), -1.0, 1.0);
    let tan_g2 = sqrt(max(1.0 - cos_g, 0.0) / max(1.0 + cos_g, 1.0e-12));

    // Double Henyey-Greenstein phase function (positive c = backscattering, normalized over 4 pi).
    let b2 = b * b;
    let d1 = max(1.0 - 2.0 * b * cos_g + b2, 1.0e-6);
    let d2 = max(1.0 + 2.0 * b * cos_g + b2, 1.0e-6);
    let p_g = 0.5 * (1.0 + c) * (1.0 - b2) / (d1 * sqrt(d1))
            + 0.5 * (1.0 - c) * (1.0 - b2) / (d2 * sqrt(d2));

    // Shadow-hiding opposition effect (SHOE) and coherent backscatter opposition effect (CBOE).
    let b_s = b_s0 / (1.0 + tan_g2 / h_s);
    var b_c = 0.0;
    if (b_c0 > 0.0) {
        let uc = tan_g2 / h_c;
        let term = select((1.0 - exp(-uc)) / uc, 1.0, uc < 1.0e-4);
        b_c = b_c0 * (1.0 + term) / (2.0 * (1.0 + uc) * (1.0 + uc));
    }

    // Macroscopic roughness shadowing-hiding (Hapke 2012 Eqs. 12.47-12.51).
    var mu0e = mu0;
    var mue = mu;
    var s_rec = 1.0;
    if (theta_p >= 1.0e-4) {
        let sin_i = sqrt(max(1.0 - mu0 * mu0, 0.0));
        let sin_e = sqrt(max(1.0 - mu * mu, 0.0));
        let tan_t = tan(theta_p);
        let cot_t = 1.0 / tan_t;
        let chi = 1.0 / sqrt(1.0 + PI * tan_t * tan_t);
        let sin_ie = sin_i * sin_e;
        let cos_psi = select(1.0, clamp((cos_g - mu0 * mu) / sin_ie, -1.0, 1.0), sin_ie > 1.0e-6);
        let psi = acos(clamp(cos_psi, -1.0, 1.0));
        let sin2_h = 0.5 * (1.0 - cos_psi);
        let f_psi = select(exp(-2.0 * tan(0.5 * psi)), 0.0, psi > PI - 1.0e-4);

        let e1_i = hapke_e1(mu0, sin_i, cot_t);
        let e2_i = hapke_e2(mu0, sin_i, cot_t);
        let e1_e = hapke_e1(mu, sin_e, cot_t);
        let e2_e = hapke_e2(mu, sin_e, cot_t);

        let mu0e0 = chi * (mu0 + sin_i * tan_t * e2_i / max(2.0 - e1_i, 1.0e-6));
        let mue0 = chi * (mu + sin_e * tan_t * e2_e / max(2.0 - e1_e, 1.0e-6));

        var d_s = 1.0;
        if (mu0 >= mu) {
            // i <= e
            let den = max(2.0 - e1_e - (psi * INV_PI) * e1_i, 1.0e-6);
            mu0e = chi * (mu0 + sin_i * tan_t * (cos_psi * e2_e + sin2_h * e2_i) / den);
            mue = chi * (mu + sin_e * tan_t * (e2_e - sin2_h * e2_i) / den);
            d_s = max(1.0 - f_psi + f_psi * chi * (mu0 / max(mu0e0, 1.0e-6)), 1.0e-6);
        } else {
            // e < i (symmetric reciprocal branch)
            let den = max(2.0 - e1_i - (psi * INV_PI) * e1_e, 1.0e-6);
            mue = chi * (mu + sin_e * tan_t * (cos_psi * e2_i + sin2_h * e2_e) / den);
            mu0e = chi * (mu0 + sin_i * tan_t * (e2_i - sin2_h * e2_e) / den);
            d_s = max(1.0 - f_psi + f_psi * chi * (mu / max(mue0, 1.0e-6)), 1.0e-6);
        }
        mu0e = max(mu0e, 1.0e-6);
        mue = max(mue, 1.0e-6);
        s_rec = (mu0e * mue) / max(mu0e0 * mue0, 1.0e-6) * (chi / d_s);
    }

    // Multiple-scattering IMSA term with porosity factor K(phi).
    let m_imsa = max(hapke_h(mu0e / k_phi, w) * hapke_h(mue / k_phi, w) - 1.0, 0.0);
    let base = (w * k_phi * 0.25 * INV_PI) / max(mu0e + mue, 1.0e-6);
    return max(base * (p_g * (1.0 + b_s) + m_imsa) * (1.0 + b_c) * s_rec, 0.0);
}

fn hapke_eval(m: Mat, alb: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let f = hapke_eval_scalar(m, m.hapke0.x, wo, wi);
    return alb * f;
}

// 4-channel analytic Chandrasekhar H-function sharing the wavelength-invariant log term.
fn hapke_h4(x_in: f32, ln_term: f32, w: vec4<f32>, r0: vec4<f32>) -> vec4<f32> {
    let x = max(x_in, 1.0e-6);
    let t = r0 + (0.5 * ln_term) * (vec4<f32>(1.0) - (2.0 * x) * r0);
    return vec4<f32>(1.0) / max(vec4<f32>(1.0) - (w * x) * t, vec4<f32>(1.0e-4));
}

// Vectorized 4-wavelength Hapke (2012) / Sato et al. (2014) IMSA BRDF matching `hapke_eval_scalar`:
// computes roughness, shadowing, phase function, SHOE, and CBOE once, then evaluates H(mu, gamma) across w4.
fn hapke_eval_spec4(mat: Mat, w4: vec4<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    if (wo.z <= 1.0e-6 || wi.z <= 1.0e-6) {
        return vec4<f32>(0.0);
    }
    let w = clamp(w4, vec4<f32>(0.0), vec4<f32>(0.9999));
    let b = clamp(mat.hapke0.y, 0.0, 0.999);
    let c = clamp(mat.hapke0.z, -1.0, 1.0);
    let b_s0 = max(mat.hapke0.w, 0.0);
    let h_s = max(mat.hapke1.x, 1.0e-4);
    let b_c0 = max(mat.hapke1.y, 0.0);
    let h_c = max(mat.hapke1.z, 1.0e-4);
    let theta_p = clamp(mat.hapke1.w, 0.0, 1.3962634); // <= 80 deg
    let k_phi = max(mat.hapke_k, 1.0);

    let mu = wo.z;
    let mu0 = wi.z;
    let cos_g = clamp(dot(wo, wi), -1.0, 1.0);
    let tan_g2 = sqrt(max(1.0 - cos_g, 0.0) / max(1.0 + cos_g, 1.0e-12));

    // Double Henyey-Greenstein phase function (positive c = backscattering, normalized over 4 pi).
    let b2 = b * b;
    let d1 = max(1.0 - 2.0 * b * cos_g + b2, 1.0e-6);
    let d2 = max(1.0 + 2.0 * b * cos_g + b2, 1.0e-6);
    let p_g = 0.5 * (1.0 + c) * (1.0 - b2) / (d1 * sqrt(d1))
            + 0.5 * (1.0 - c) * (1.0 - b2) / (d2 * sqrt(d2));

    // Shadow-hiding opposition effect (SHOE) and coherent backscatter opposition effect (CBOE).
    let b_s = b_s0 / (1.0 + tan_g2 / h_s);
    var b_c = 0.0;
    if (b_c0 > 0.0) {
        let uc = tan_g2 / h_c;
        let term = select((1.0 - exp(-uc)) / uc, 1.0, uc < 1.0e-4);
        b_c = b_c0 * (1.0 + term) / (2.0 * (1.0 + uc) * (1.0 + uc));
    }

    // Macroscopic roughness shadowing-hiding (Hapke 2012 Eqs. 12.47-12.51).
    var mu0e = mu0;
    var mue = mu;
    var s_rec = 1.0;
    if (theta_p >= 1.0e-4) {
        let sin_i = sqrt(max(1.0 - mu0 * mu0, 0.0));
        let sin_e = sqrt(max(1.0 - mu * mu, 0.0));
        let tan_t = tan(theta_p);
        let cot_t = 1.0 / tan_t;
        let chi = 1.0 / sqrt(1.0 + PI * tan_t * tan_t);
        let sin_ie = sin_i * sin_e;
        let cos_psi = select(1.0, clamp((cos_g - mu0 * mu) / sin_ie, -1.0, 1.0), sin_ie > 1.0e-6);
        let psi = acos(clamp(cos_psi, -1.0, 1.0));
        let sin2_h = 0.5 * (1.0 - cos_psi);
        let f_psi = select(exp(-2.0 * tan(0.5 * psi)), 0.0, psi > PI - 1.0e-4);

        let e1_i = hapke_e1(mu0, sin_i, cot_t);
        let e2_i = hapke_e2(mu0, sin_i, cot_t);
        let e1_e = hapke_e1(mu, sin_e, cot_t);
        let e2_e = hapke_e2(mu, sin_e, cot_t);

        let mu0e0 = chi * (mu0 + sin_i * tan_t * e2_i / max(2.0 - e1_i, 1.0e-6));
        let mue0 = chi * (mu + sin_e * tan_t * e2_e / max(2.0 - e1_e, 1.0e-6));

        var d_s = 1.0;
        if (mu0 >= mu) {
            let den = max(2.0 - e1_e - (psi * INV_PI) * e1_i, 1.0e-6);
            mu0e = chi * (mu0 + sin_i * tan_t * (cos_psi * e2_e + sin2_h * e2_i) / den);
            mue = chi * (mu + sin_e * tan_t * (e2_e - sin2_h * e2_i) / den);
            d_s = max(1.0 - f_psi + f_psi * chi * (mu0 / max(mu0e0, 1.0e-6)), 1.0e-6);
        } else {
            let den = max(2.0 - e1_i - (psi * INV_PI) * e1_e, 1.0e-6);
            mue = chi * (mu + sin_e * tan_t * (cos_psi * e2_i + sin2_h * e2_e) / den);
            mu0e = chi * (mu0 + sin_i * tan_t * (e2_i - sin2_h * e2_e) / den);
            d_s = max(1.0 - f_psi + f_psi * chi * (mu / max(mue0, 1.0e-6)), 1.0e-6);
        }
        mu0e = max(mu0e, 1.0e-6);
        mue = max(mue, 1.0e-6);
        s_rec = (mu0e * mue) / max(mu0e0 * mue0, 1.0e-6) * (chi / d_s);
    }

    // Multiple-scattering IMSA term across all 4 wavelengths with shared log((1 + x) / x).
    let x0 = max(mu0e / k_phi, 1.0e-6);
    let xe = max(mue / k_phi, 1.0e-6);
    let ln0 = log((1.0 + x0) / x0);
    let lne = log((1.0 + xe) / xe);
    let gamma = sqrt(max(vec4<f32>(1.0) - w, vec4<f32>(0.0)));
    let r0 = (vec4<f32>(1.0) - gamma) / (vec4<f32>(1.0) + gamma);
    let m_imsa = max(hapke_h4(x0, ln0, w, r0) * hapke_h4(xe, lne, w, r0) - vec4<f32>(1.0), vec4<f32>(0.0));
    let inv_base = (k_phi * 0.25 * INV_PI) / max(mu0e + mue, 1.0e-6);
    let base = w * inv_base;
    let common_s = (1.0 + b_c) * s_rec;
    return max(base * (vec4<f32>(p_g * (1.0 + b_s)) + m_imsa) * common_s, vec4<f32>(0.0));
}

// 4-wavelength spectral BSDF evaluation (pure BRDF f_r [sr^-1], without extra cos_i).
// Evaluates Hapke multiple scattering per wavelength w_j = clamp(m.hapke0.x * alb4[j], 0, 0.9999),
// and GGX/EON/Lambert directly in 4-wavelength space with zero RGB round-trip bias.
fn bsdf_eval_spec4(m: Mat, alb4: vec4<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return vec4<f32>(0.0);
    }
    if (m.bsdf_kind == 2u) {
        return hapke_eval_spec4(m, m.hapke0.x * alb4, wo, wi);
    }
    let diff_s = diffuse_eon(vec3<f32>(1.0), m.diffuse_rough, wo, wi).x;
    if (!m.spec) {
        return alb4 * diff_s;
    }
    let a = alpha_of(m.rough);
    let h = normalize(wo + wi);
    let ch = max(dot(wo, h), 0.0);
    let dv = ggx_d(h.z, a) * ggx_v(wo.z, wi.z, a);
    let mc = 1.0 - clamp(ch, 0.0, 1.0);
    let mc5 = mc * mc * mc * mc * mc;
    var f_m = vec4<f32>(0.0);
    if (m.metallic > 0.0) {
        var comp = vec4<f32>(1.0);
        if (!no_comp()) {
            let e1 = e1_of(wo.z, m.rough);
            comp = vec4<f32>(1.0) + alb4 * ((1.0 - e1) / e1);
        }
        let fres = alb4 + (vec4<f32>(1.0) - alb4) * mc5;
        f_m = fres * dv * comp;
    }
    var f_d = vec4<f32>(0.0);
    if (m.metallic < 1.0) {
        let fres_d = 0.04 + 0.96 * mc5;
        let spec_d = fres_d * dv;
        var diff_w = 1.0 - fres_d;
        if (!no_comp()) {
            let edo = ed_of(wo.z, m.rough);
            let edi = ed_of(wi.z, m.rough);
            diff_w = (1.0 - edo) * (1.0 - edi) / (1.0 - ebar_of(m.rough));
        }
        f_d = vec4<f32>(spec_d) + alb4 * (diff_s * diff_w);
    }
    return m.metallic * f_m + (1.0 - m.metallic) * f_d;
}

fn hapke_cone_h(m: Mat) -> f32 {
    let alpha_c = clamp(4.0 * max(m.hapke1.x, 1.0e-4), 0.08, 0.65);
    return 1.0 - cos(alpha_c);
}

fn hapke_opp_prob(m: Mat) -> f32 {
    let bs0 = max(m.hapke0.w, 0.0);
    return select(0.0, clamp(bs0 / (bs0 + 6.0), 0.05, 0.35), bs0 > 0.0);
}

fn hapke_pdf(m: Mat, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return 0.0;
    }
    let p_opp = hapke_opp_prob(m);
    let p_cos = wi.z * INV_PI;
    if (p_opp <= 0.0) {
        return p_cos;
    }
    let hc = hapke_cone_h(m);
    let p_cone = select(0.0, 1.0 / (2.0 * PI * hc), 1.0 - dot(wo, wi) <= hc);
    return p_opp * p_cone + (1.0 - p_opp) * p_cos;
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
    if (m.bsdf_kind == 2u) {
        return hapke_eval(m, alb, wo, wi);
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
    if (m.bsdf_kind == 2u) {
        return hapke_pdf(m, wo, wi);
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
    if (m.bsdf_kind == 2u) {
        let p_opp = hapke_opp_prob(m);
        if (u.x < p_opp) {
            let hc = hapke_cone_h(m);
            let ct = 1.0 - u.y * hc;
            let st = sqrt(max(u.y * hc * (2.0 - u.y * hc), 0.0));
            let phi = 2.0 * PI * u.z;
            wi = to_world(make_basis(wo), vec3<f32>(st * cos(phi), st * sin(phi), ct));
        } else {
            wi = cosine_hemisphere(u.yz);
        }
    } else if (!m.spec) {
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
