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
