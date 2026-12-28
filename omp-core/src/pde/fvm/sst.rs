//! Menter k-ω SST turbulence model constants and blending functions.
//!
//! Menter 1994, "Two-equation eddy-viscosity turbulence models for engineering applications",
//! AIAA J. 32(8):1598–1605; Menter, Kuntz & Langtry 2003, "Ten years of industrial experience with
//! the SST turbulence model", Turbulence, Heat and Mass Transfer 4 (the "SST-2003" variant with the
//! production limiter 10 β* k ω and the strain-rate form of the eddy viscosity limiter). The
//! constants are those of Menter 1994 (σ_k1 = 0.85, σ_k2 = 1, σ_ω1 = 0.5, σ_ω2 = 0.856, β₁ = 0.075,
//! β₂ = 0.0828, β* = 0.09, γ₁ = 5/9, γ₂ = 0.44, a₁ = 0.31, κ = 0.41).
//!
//! Wall treatment (cell-centred, near-wall cells): ω_vis = 6ν/(β₁ y²) (Wilcox 2006, eq. 4.199),
//! ω_log = √k / (C_μ^¼ κ y), automatic blend ω = √(ω_vis² + ω_log²) (Menter & Esch 2001, "Elements of
//! industrial heat transfer predictions", 16th Brazilian Congress of Mechanical Engineering). Wall
//! eddy viscosity of the log layer ν_t,w = ν (κ y⁺ / ln(E y⁺) − 1) for y⁺ > y⁺_lam, from the log law
//! of the wall with the wall shear stress from k (Launder & Spalding 1974, CMAME 3:269).

pub const ALPHA_K1: f64 = 0.85;
pub const ALPHA_K2: f64 = 1.0;
pub const ALPHA_W1: f64 = 0.5;
pub const ALPHA_W2: f64 = 0.856;
pub const GAMMA1: f64 = 5.0 / 9.0;
pub const GAMMA2: f64 = 0.44;
pub const BETA1: f64 = 0.075;
pub const BETA2: f64 = 0.0828;
pub const BETA_STAR: f64 = 0.09;
pub const A1: f64 = 0.31;
pub const B1: f64 = 1.0;
pub const C1: f64 = 10.0;
/// von Kármán constant
pub const KAPPA: f64 = 0.41;
/// log-law roughness constant (smooth wall)
pub const E_LOG: f64 = 9.8;
/// C_μ^¼
pub fn cmu25() -> f64 {
    BETA_STAR.powf(0.25)
}

/// y⁺ at which the linear and log laws intersect: y⁺ = ln(E y⁺)/κ (≈ 11.53).
pub fn y_plus_lam() -> f64 {
    let mut y = 11.0;
    for _ in 0..20 {
        y = (E_LOG * y).ln() / KAPPA;
    }
    y
}

/// Reichardt's (1951, ZAMM 31:208) law of the wall, valid from the viscous sublayer through the buffer
/// layer into the log layer: u⁺ = ln(1 + κ y⁺)/κ + C [1 − e^(−y⁺/χ) − (y⁺/χ) e^(−b y⁺)], C = 7.8,
/// χ = 11, b = 0.33. u⁺ = y⁺ − O(y⁺²) at the wall and ln(y⁺)/κ + 5.6 in the log layer.
#[inline]
pub fn u_plus_reichardt(yp: f64) -> f64 {
    let yp = yp.max(0.0);
    (1.0 + KAPPA * yp).ln() / KAPPA + 7.8 * (1.0 - (-yp / 11.0).exp() - (yp / 11.0) * (-0.33 * yp).exp())
}

/// Wall-function eddy viscosity of a wall face, ν_t,w = ν (y* / u⁺(y*) − 1) ≥ 0 with the k-based
/// y* = C_μ^¼ √k y / ν: the effective wall viscosity that gives τ_w = ρ u* U_P / u⁺(y*) with the
/// velocity scale u* = C_μ^¼ √k. Continuous in y*, so wall cells cannot flip between a laminar and a
/// log-law treatment from one iteration to the next (a hard switch at y⁺_lam makes the steady
/// residuals stall in a limit cycle when wall cells sit near y⁺ ≈ 11).
#[inline]
pub fn wall_nut(yp: f64, nu: f64) -> f64 {
    let up = u_plus_reichardt(yp);
    if up <= 1e-12 { 0.0 } else { nu * (yp / up - 1.0).max(0.0) }
}

/// Weight of the log-law production in a wall cell, 1 − exp(−(y*/y⁺_lam)⁴): 0 in the viscous
/// sublayer, 0.7 at y⁺_lam, 1 from y* ≈ 18 on (smooth replacement of the switch at y⁺_lam).
#[inline]
pub fn log_weight(yp: f64) -> f64 {
    1.0 - (-(yp.max(0.0) / 11.53).powi(4)).exp()
}

/// Kader (1981, *Int. J. Heat Mass Transfer* 24(9):1541–1544) universal thermal law of the wall
/// spanning the conductive sublayer, buffer layer, and logarithmic region across Prandtl numbers:
/// `T⁺ = Pr y⁺ e^(−Γ) + [2.12 ln(1 + y⁺) + β(Pr)] e^(−1/Γ)` with
/// `Γ = 0.01 (Pr y⁺)⁴ / (1 + 5 Pr³ y⁺)` and `β(Pr) = (3.85 Pr^(1/3) − 1.3)² + 2.12 ln(Pr)`.
#[inline]
pub fn t_plus_kader(yp: f64, pr: f64) -> f64 {
    let yp = yp.max(0.0);
    let pr = pr.max(1e-12);
    let py = pr * yp;
    let gamma = 0.01 * py.powi(4) / (1.0 + 5.0 * pr * pr * pr * yp);
    let beta = (3.85 * pr.powf(1.0 / 3.0) - 1.3).powi(2) + 2.12 * pr.ln();
    py * (-gamma).exp() + (2.12 * (1.0 + yp).ln() + beta) * (-1.0 / gamma.max(1e-30)).exp()
}

/// Effective wall-face thermal diffusivity `α_eff = ν max(y⁺ / T⁺(y⁺, Pr), 1 / Pr)` [m²/s] from
/// Kader's (1981) universal temperature profile, giving `q_w = ρ c_p α_eff (T_w − T_P) / y` and
/// reducing smoothly to the molecular diffusivity `ν / Pr` as `y⁺ → 0`.
#[inline]
pub fn wall_alpha_eff(yp: f64, nu: f64, pr: f64) -> f64 {
    let pr = pr.max(1e-12);
    if yp <= 1e-12 {
        return nu / pr;
    }
    let tp = t_plus_kader(yp, pr);
    if tp <= 1e-30 { nu / pr } else { nu * (yp / tp).max(1.0 / pr) }
}

#[inline]
pub fn blend(f1: f64, a: f64, b: f64) -> f64 {
    f1 * a + (1.0 - f1) * b
}

/// Blending functions (F1, F2) of one cell (Menter 1994 eqs. 14 and 24; cross-diffusion floor 10⁻¹⁰ as in Menter et al. 2003, and the arguments of
/// the tanh capped so that the powers stay finite).
#[inline]
pub fn f1_f2(k: f64, w: f64, y: f64, nu: f64, cdkw: f64) -> (f64, f64) {
    let k = k.max(0.0);
    let w = w.max(1e-300);
    if !y.is_finite() {
        return (0.0, 0.0);
    }
    let y2 = (y * y).max(1e-300);
    let cdp = cdkw.max(1e-10);
    let a = (k.sqrt() / (BETA_STAR * w * y)).max(500.0 * nu / (y2 * w));
    let arg1 = a.min(4.0 * ALPHA_W2 * k / (cdp * y2)).min(10.0);
    let arg2 = (2.0 * k.sqrt() / (BETA_STAR * w * y)).max(500.0 * nu / (y2 * w)).min(100.0);
    ((arg1.powi(4)).tanh(), (arg2 * arg2).tanh())
}

/// Eddy viscosity ν_t = a₁ k / max(a₁ ω, b₁ F₂ S) with S = √(2 S_ij S_ij).
#[inline]
pub fn nut(k: f64, w: f64, f2: f64, s: f64) -> f64 {
    A1 * k.max(0.0) / (A1 * w).max(B1 * f2 * s).max(1e-300)
}

// ------------------------------------------------------------------------------------------------
// Turbulent buoyancy production (SGDH, Boussinesq approximation)
// ------------------------------------------------------------------------------------------------

/// Kinematic turbulent buoyancy production `G_b = β (ν_t / Pr_t) (g · ∇T)` [m²/s³] under the
/// Boussinesq approximation `f_b = −β (T − T_ref) g` and simple gradient diffusion hypothesis
/// `⟨u' T'⟩ = −(ν_t / Pr_t) ∇T` (Henkes, Van Der Vlugt & Hoogendoorn 1991, *Int. J. Heat Mass
/// Transfer* 34(2):377–388). Positive in unstable stratification (`g · ∇T > 0`, hot fluid below
/// cold), negative (damping) in stable stratification (`g · ∇T < 0`).
#[inline]
pub fn buoyancy_gb(beta: f64, nut: f64, prt: f64, g: [f64; 3], grad_t: [f64; 3]) -> f64 {
    let gdt = g[0] * grad_t[0] + g[1] * grad_t[1] + g[2] * grad_t[2];
    beta * (nut.max(0.0) / prt.max(1e-12)) * gdt
}

/// Flow-to-gravity alignment factor `C_3ε = tanh(|u_∥ / u_⊥|)` (Henkes et al. 1991). When the
/// perpendicular speed vanishes (e.g. pure vertical boundary layer or fluid at rest), returns
/// `1.0` for unstable buoyancy (`G_b ≥ 0`) and `0.0` for stable stratification (`G_b < 0`).
#[inline]
pub fn buoyancy_c3(u: [f64; 3], g: [f64; 3], gb: f64) -> f64 {
    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if g2 <= 1e-60 {
        return 0.0;
    }
    let ginv = 1.0 / g2.sqrt();
    let u_par = (u[0] * g[0] + u[1] * g[1] + u[2] * g[2]).abs() * ginv;
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let u_perp = (u2 - u_par * u_par).max(0.0).sqrt();
    if u_perp <= 1e-12 * (u_par + 1e-12) {
        if gb >= 0.0 { 1.0 } else { 0.0 }
    } else {
        (u_par / u_perp).tanh()
    }
}

/// Buoyancy source in the specific-dissipation-rate equation [1/s²], obtained by transforming
/// `G_{b,ε} = C_{1ε} (ε/k) C_{3ε} G_b` with `ε = β* k ω` and `C_{1ε} = γ_ω + 1`:
/// `G_{b,ω} = ((γ_ω + 1) C_{3ε} − 1) (ω / k) G_b`.
#[inline]
pub fn buoyancy_omega_source(gamma_w: f64, k: f64, omega: f64, gb: f64, c3: f64) -> f64 {
    ((gamma_w + 1.0) * c3 - 1.0) * (omega.max(0.0) / k.max(1e-14)) * gb
}

/// Symmetric Reynolds-stress buoyancy production tensor
/// `G_{b,ij} = β (ν_t / Pr_t) (g_i ∂T/∂x_j + g_j ∂T/∂x_i)` [m²/s³] in `(xx, yy, zz, xy, xz, yz)`
/// order. Its half-trace equals [`buoyancy_gb`] identically.
#[inline]
pub fn buoyancy_rsm_tensor(beta: f64, nut: f64, prt: f64, g: [f64; 3], grad_t: [f64; 3]) -> [f64; 6] {
    let c = beta * (nut.max(0.0) / prt.max(1e-12));
    [
        2.0 * c * g[0] * grad_t[0],
        2.0 * c * g[1] * grad_t[1],
        2.0 * c * g[2] * grad_t[2],
        c * (g[0] * grad_t[1] + g[1] * grad_t[0]),
        c * (g[0] * grad_t[2] + g[2] * grad_t[0]),
        c * (g[1] * grad_t[2] + g[2] * grad_t[1]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buoyancy_production_signs_and_trace() {
        let g = [0.0, -9.81, 0.0];
        let beta = 3.4e-3;
        let nut = 1e-3;
        let prt = 0.85;
        // Unstable (hot bottom: dT/dy < 0) -> G_b > 0
        let gb_u = buoyancy_gb(beta, nut, prt, g, [0.0, -10.0, 0.0]);
        assert!(gb_u > 0.0);
        // Stable (hot top: dT/dy > 0) -> G_b < 0
        let gb_s = buoyancy_gb(beta, nut, prt, g, [0.0, 10.0, 0.0]);
        assert!(gb_s < 0.0 && (gb_s + gb_u).abs() < 1e-15);
        // Alignment limits
        assert!((buoyancy_c3([0.0, 1.0, 0.0], g, gb_u) - 1.0).abs() < 1e-12);
        assert!((buoyancy_c3([1.0, 0.0, 0.0], g, gb_s) - 0.0).abs() < 1e-12);
        assert!(buoyancy_omega_source(GAMMA1, 0.1, 2.0, gb_u, 1.0) > 0.0);
        assert!(buoyancy_omega_source(GAMMA1, 0.1, 2.0, gb_s, 0.0) > 0.0);
        // RSM half-trace equals G_b
        let gt = [3.0, -10.0, 2.0];
        let gb_r = buoyancy_rsm_tensor(beta, nut, prt, g, gt);
        let half_tr = 0.5 * (gb_r[0] + gb_r[1] + gb_r[2]);
        assert!((half_tr - buoyancy_gb(beta, nut, prt, g, gt)).abs() < 1e-15);
    }
}
