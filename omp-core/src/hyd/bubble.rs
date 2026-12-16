//! Rayleigh–Plesset dynamics of a vapour / gas bubble in a liquid (nuclei of cavitation).
//!
//! ```text
//!   R·R̈ + 3/2·Ṙ² = (p_B − p_∞)/ρ,     p_B = p_v + p_g0·(R₀/R)^(3κ) − 2σ/R − 4μ·Ṙ/R
//! ```
//!
//! R bubble radius, p_∞ the liquid pressure far from the bubble (the node pressure), p_v the vapour pressure,
//! p_g0 the gas partial pressure at the radius R₀ (polytropic exponent κ), σ the surface tension, μ the dynamic
//! viscosity. The equation is stiff near a collapse, so it is integrated with an adaptive Cash–Karp RK45 scheme
//! inside every network step; the collapse is stopped at `r_min·R₀` (the gas pressure rebounds before that for
//! non-condensable gas content). For a vapour-free, tension-free bubble the Rayleigh collapse time
//! t_c = 0.91468·R₀·√(ρ/Δp) is recovered.

/// A bubble of the Rayleigh–Plesset model.
#[derive(Clone, Debug)]
pub struct Bubble {
    pub r: f64,
    pub rd: f64,
    pub r0: f64,
    pub p_g0: f64,
    pub kappa: f64,
    pub sigma: f64,
    pub rho: f64,
    pub mu: f64,
    pub p_vap: f64,
    /// radius [fraction of R₀] at which a collapse is held
    pub r_min: f64,
}

impl Bubble {
    /// A bubble of radius `r0` in equilibrium with the liquid pressure `p_inf0`: p_g0 = p_∞ − p_v + 2σ/R₀.
    pub fn equilibrium(r0: f64, p_inf0: f64, p_vap: f64, sigma: f64, rho: f64, mu: f64, kappa: f64) -> Bubble {
        let p_g0 = (p_inf0 - p_vap + 2.0 * sigma / r0).max(0.0);
        Bubble { r: r0, rd: 0.0, r0, p_g0, kappa, sigma, rho, mu, p_vap, r_min: 1e-3 }
    }

    /// Wall acceleration R̈ at radius `r`, wall speed `rd` and far-field pressure `p_inf`.
    pub fn accel(&self, r: f64, rd: f64, p_inf: f64) -> f64 {
        let p_g = self.p_g0 * (self.r0 / r).powf(3.0 * self.kappa);
        let p_b = self.p_vap + p_g - 2.0 * self.sigma / r - 4.0 * self.mu * rd / r;
        ((p_b - p_inf) / self.rho - 1.5 * rd * rd) / r
    }

    /// Bubble volume [m³].
    pub fn volume(&self) -> f64 {
        4.0 / 3.0 * std::f64::consts::PI * self.r.powi(3)
    }

    /// Volume growth rate [m³/s].
    pub fn dvdt(&self) -> f64 {
        4.0 * std::f64::consts::PI * self.r * self.r * self.rd
    }

    /// Advances the bubble over `dt` with the far-field pressure `p_inf` (held constant); returns the number of sub-steps.
    pub fn advance(&mut self, p_inf: f64, dt: f64) -> usize {
        let mut t = 0.0;
        let mut h = dt;
        let mut n = 0;
        let r_floor = self.r_min * self.r0;
        while t < dt && n < 200_000 {
            h = h.min(dt - t);
            let (y_new, err) = self.rk45(p_inf, h);
            let scale = 1e-9 * self.r.abs().max(1e-12) + 1e-9 * h * self.rd.abs();
            if err <= scale || h < 1e-15 {
                self.r = y_new.0;
                self.rd = y_new.1;
                t += h;
                if self.r <= r_floor {
                    self.r = r_floor;
                    self.rd = self.rd.max(0.0);
                }
                h *= (0.9 * (scale / err.max(1e-300)).powf(0.2)).clamp(0.2, 5.0);
            } else {
                h *= (0.9 * (scale / err).powf(0.25)).clamp(0.1, 0.9);
            }
            n += 1;
        }
        n
    }

    /// One Cash–Karp step: new (R, Ṙ) and an error estimate on R.
    fn rk45(&self, p_inf: f64, h: f64) -> ((f64, f64), f64) {
        let f = |r: f64, v: f64| -> (f64, f64) { (v, self.accel(r.max(1e-12), v, p_inf)) };
        let (r, v) = (self.r, self.rd);
        let k1 = f(r, v);
        let k2 = f(r + h * 0.2 * k1.0, v + h * 0.2 * k1.1);
        let k3 = f(r + h * (3.0 / 40.0 * k1.0 + 9.0 / 40.0 * k2.0), v + h * (3.0 / 40.0 * k1.1 + 9.0 / 40.0 * k2.1));
        let k4 = f(r + h * (0.3 * k1.0 - 0.9 * k2.0 + 1.2 * k3.0), v + h * (0.3 * k1.1 - 0.9 * k2.1 + 1.2 * k3.1));
        let k5 = f(
            r + h * (-11.0 / 54.0 * k1.0 + 2.5 * k2.0 - 70.0 / 27.0 * k3.0 + 35.0 / 27.0 * k4.0),
            v + h * (-11.0 / 54.0 * k1.1 + 2.5 * k2.1 - 70.0 / 27.0 * k3.1 + 35.0 / 27.0 * k4.1),
        );
        let k6 = f(
            r + h
                * (1631.0 / 55296.0 * k1.0
                    + 175.0 / 512.0 * k2.0
                    + 575.0 / 13824.0 * k3.0
                    + 44275.0 / 110592.0 * k4.0
                    + 253.0 / 4096.0 * k5.0),
            v + h
                * (1631.0 / 55296.0 * k1.1
                    + 175.0 / 512.0 * k2.1
                    + 575.0 / 13824.0 * k3.1
                    + 44275.0 / 110592.0 * k4.1
                    + 253.0 / 4096.0 * k5.1),
        );
        let (c1, c3, c4, c6) = (37.0 / 378.0, 250.0 / 621.0, 125.0 / 594.0, 512.0 / 1771.0);
        let (d1, d3, d4, d5, d6) = (2825.0 / 27648.0, 18575.0 / 48384.0, 13525.0 / 55296.0, 277.0 / 14336.0, 0.25);
        let r5 = r + h * (c1 * k1.0 + c3 * k3.0 + c4 * k4.0 + c6 * k6.0);
        let v5 = v + h * (c1 * k1.1 + c3 * k3.1 + c4 * k4.1 + c6 * k6.1);
        let r4 = r + h * (d1 * k1.0 + d3 * k3.0 + d4 * k4.0 + d5 * k5.0 + d6 * k6.0);
        ((r5, v5), (r5 - r4).abs())
    }
}

/// Time [s] for a vapour-free bubble to collapse under the constant pressure difference `dp` (Rayleigh):
/// t_c = 0.91468·R₀·√(ρ/Δp).
pub fn rayleigh_collapse_time(r0: f64, rho: f64, dp: f64) -> f64 {
    0.914_681 * r0 * (rho / dp).sqrt()
}
