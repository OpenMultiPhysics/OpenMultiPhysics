//! Thermoset cure kinetics and cure-dependent matrix properties.
//!
//! * Kamal & Sourour (1973, Polym. Eng. Sci. 13, 59–64) autocatalytic kinetics:
//!   dα/dt = (k1 + k2 α^m) (1 − α)^n, k_i = A_i exp(−E_i / (R T)), α degree of cure [0, 1],
//!   A_i in 1/s, E_i in J/mol, T in K.
//! * Optional diffusion control (Cole, Hechler & Noël 1991): the rate is divided by
//!   1 + exp(C (α − α_c0 − α_cT T)).
//! * Glass transition (DiBenedetto 1987; Pascault & Williams 1990):
//!   (Tg − Tg0)/(Tg∞ − Tg0) = λα / (1 − (1 − λ) α).
//! * Cure-hardening instantaneously linear elastic (CHILE) modulus (Bogetti & Gillespie 1992,
//!   J. Compos. Mater. 26, 626–660): α_mod = (α − α_gel)/(α_diff − α_gel) ∈ [0, 1],
//!   E = (1 − α_mod) E0 + α_mod E∞ + γ α_mod (1 − α_mod)(E∞ − E0).
//! * Chemical shrinkage linear in α (Bogetti & Gillespie 1992): volumetric strain ΔV/V = −v_sh α, linear
//!   strain ε_sh = (1 − v_sh α)^{1/3} − 1.
//! * Adiabatic exotherm (optional): ρ c_p dT/dt = ρ H_r dα/dt (H_r total heat of reaction, J/kg).

/// Gas constant (J/(mol·K)).
pub const R_GAS: f64 = 8.314_462_618;

/// Kamal–Sourour parameters.
#[derive(Clone, Copy, Debug)]
pub struct KamalSourour {
    pub a1: f64,
    pub e1: f64,
    pub a2: f64,
    pub e2: f64,
    pub m: f64,
    pub n: f64,
    /// diffusion-control coefficients (C, α_c0, α_cT); C = 0 disables
    pub diff_c: f64,
    pub alpha_c0: f64,
    pub alpha_ct: f64,
}

impl KamalSourour {
    /// Cure rate dα/dt (1/s) at degree of cure `alpha` and temperature `t` (K).
    pub fn rate(&self, alpha: f64, t: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let k1 = self.a1 * (-self.e1 / (R_GAS * t)).exp();
        let k2 = self.a2 * (-self.e2 / (R_GAS * t)).exp();
        let am = if a > 0.0 { a.powf(self.m) } else { 0.0 };
        let mut r = (k1 + k2 * am) * (1.0 - a).max(0.0).powf(self.n);
        if self.diff_c > 0.0 {
            r /= 1.0 + (self.diff_c * (a - self.alpha_c0 - self.alpha_ct * t)).exp();
        }
        r
    }
}

/// One sample of a cure history.
#[derive(Clone, Copy, Debug)]
pub struct CureSample {
    pub t: f64,
    pub alpha: f64,
    pub temp: f64,
    pub rate: f64,
}

/// Integrates α(t) with classical RK4 over `n_steps` steps for a prescribed temperature history
/// `temp(t)` (K), or, with `adiabatic = Some(H_r / c_p)` (K), for the adiabatic exotherm starting
/// at temp(0). Returns the samples at every step.
pub fn integrate(
    ks: &KamalSourour,
    temp: &dyn Fn(f64) -> f64,
    alpha0: f64,
    t_end: f64,
    n_steps: usize,
    adiabatic: Option<f64>,
) -> Vec<CureSample> {
    let n = n_steps.max(1);
    let h = t_end / n as f64;
    let mut a = alpha0;
    let mut tk = temp(0.0);
    let mut out = Vec::with_capacity(n + 1);
    let f = |time: f64, a: f64, tk: f64| -> (f64, f64) {
        let tt = if adiabatic.is_some() { tk } else { temp(time) };
        let r = ks.rate(a, tt);
        (r, adiabatic.map(|dt| dt * r).unwrap_or(0.0))
    };
    out.push(CureSample { t: 0.0, alpha: a, temp: tk, rate: ks.rate(a, tk) });
    for i in 0..n {
        let t0 = i as f64 * h;
        let (k1a, k1t) = f(t0, a, tk);
        let (k2a, k2t) = f(t0 + 0.5 * h, a + 0.5 * h * k1a, tk + 0.5 * h * k1t);
        let (k3a, k3t) = f(t0 + 0.5 * h, a + 0.5 * h * k2a, tk + 0.5 * h * k2t);
        let (k4a, k4t) = f(t0 + h, a + h * k3a, tk + h * k3t);
        a = (a + h / 6.0 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)).min(1.0);
        if adiabatic.is_some() {
            tk += h / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        } else {
            tk = temp(t0 + h);
        }
        out.push(CureSample { t: t0 + h, alpha: a, temp: tk, rate: ks.rate(a, tk) });
    }
    out
}

/// Closed form of the isothermal n-th order case (k2 = 0, n ≠ 1): α(t) = 1 − [1 − (1 − n) k1 t]^{1/(1−n)}
/// (n = 1: 1 − e^{−k1 t}), from α = 0.
pub fn nth_order_isothermal(k1: f64, n: f64, t: f64) -> f64 {
    if (n - 1.0).abs() < 1e-12 {
        1.0 - (-k1 * t).exp()
    } else {
        let base = 1.0 - (1.0 - n) * k1 * t;
        if base <= 0.0 { 1.0 } else { 1.0 - base.powf(1.0 / (1.0 - n)) }
    }
}

/// DiBenedetto glass transition temperature (K).
pub fn dibenedetto_tg(alpha: f64, tg0: f64, tg_inf: f64, lambda: f64) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    tg0 + (tg_inf - tg0) * lambda * a / (1.0 - (1.0 - lambda) * a)
}

/// CHILE matrix modulus (Pa) of Bogetti & Gillespie.
pub fn chile_modulus(alpha: f64, e0: f64, e_inf: f64, alpha_gel: f64, alpha_diff: f64, gamma: f64) -> f64 {
    let am = ((alpha - alpha_gel) / (alpha_diff - alpha_gel)).clamp(0.0, 1.0);
    (1.0 - am) * e0 + am * e_inf + gamma * am * (1.0 - am) * (e_inf - e0)
}

/// Isotropic linear chemical shrinkage strain for total volumetric shrinkage `v_sh` (e.g. 0.06).
pub fn shrinkage_strain(alpha: f64, v_sh: f64) -> f64 {
    (1.0 - v_sh * alpha.clamp(0.0, 1.0)).cbrt() - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tg_endpoints() {
        assert!((dibenedetto_tg(0.0, 250.0, 450.0, 0.4) - 250.0).abs() < 1e-12);
        assert!((dibenedetto_tg(1.0, 250.0, 450.0, 0.4) - 450.0).abs() < 1e-9);
    }
}
