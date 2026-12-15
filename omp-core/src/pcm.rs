//! Latent-heat storage (phase-change material, PCM) by the enthalpy method: the specific enthalpy
//! h(T, φ) of a material that melts over a temperature range, with the liquid fraction φ as a state
//! that gives the material a memory (supercooling / hysteresis between melting and freezing).
//!
//! The liquid fraction rises smoothly (C¹, half cosine) over the melting range
//! [T_m − ΔT/2, T_m + ΔT/2] (the mushy zone), exactly the law of [`crate::materials::PcmParams`]:
//!
//! * φ_melt(T) = ½·(1 − cos(π·ξ)), ξ = (T − T_sol)/ΔT, T_sol = T_m − ΔT/2, clamped to [0, 1];
//! * enthalpy h(T, φ) = c_s·(T − T_sol) + (c_l − c_s)·φ·(T − T_sol) + L·φ [J/kg], zero at the solidus
//!   (L the latent heat of fusion, c_s / c_l the specific heats of the solid and the liquid); for
//!   c_l = c_s it equals `PcmParams::enthalpy_diff` (the integral of the apparent heat capacity);
//! * freezing starts below the melting range when the material supercools by ΔT_sc: the cooling branch
//!   is φ_cool(T) = φ_melt(T + ΔT_sc).
//!
//! The liquid fraction follows the play operator (an elastic-plastic memory): when the temperature
//! rises, φ = max(φ_old, φ_melt(T)); when it falls, φ = min(φ_old, φ_cool(T)). A partial melt that is
//! cooled therefore freezes only after the temperature has fallen onto the cooling branch (scanning
//! curves), while a material without supercooling (ΔT_sc = 0) follows the single curve φ_melt(T).
//!
//! The energy balance of a node of mass m is m·(h(T_new, φ_new) − h(T_old, φ_old))/Δt = ΣQ (backward
//! Euler); the nonlinear dependence of h on T is handled by the Newton iteration of the thermal network
//! with the tangent c_eff = ∂h/∂T on the active branch (apparent heat capacity, up to L·π/(2·ΔT) inside
//! the melting range).
//!
//! The conductivity of a partly molten material blends the two phases linearly in φ:
//! k = (1 − φ)·k_s + φ·k_l.

use std::f64::consts::PI;

/// Thermophysical data of a phase-change material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pcm {
    /// centre of the melting range T_m [K]
    pub t_melt: f64,
    /// width of the melting range ΔT [K] (> 0)
    pub dt_mushy: f64,
    /// latent heat of fusion L [J/kg]
    pub latent: f64,
    /// specific heat of the solid and of the liquid [J/(kg·K)]
    pub cp_s: f64,
    pub cp_l: f64,
    /// thermal conductivity of the solid and of the liquid [W/(m·K)]
    pub k_s: f64,
    pub k_l: f64,
    /// supercooling ΔT_sc [K]: freezing begins this far below the melting range (0: no hysteresis)
    pub t_hyst: f64,
}

impl Pcm {
    fn width(&self) -> f64 {
        self.dt_mushy.max(1e-6)
    }

    /// Solidus temperature [K].
    pub fn t_sol(&self) -> f64 {
        self.t_melt - 0.5 * self.width()
    }

    /// Liquidus temperature [K].
    pub fn t_liq(&self) -> f64 {
        self.t_melt + 0.5 * self.width()
    }

    /// Liquid fraction of the melting branch and its derivative dφ/dT [1/K].
    pub fn phi_melt(&self, t: f64) -> (f64, f64) {
        let w = self.width();
        let xi = (t - self.t_sol()) / w;
        if xi <= 0.0 {
            (0.0, 0.0)
        } else if xi >= 1.0 {
            (1.0, 0.0)
        } else {
            (0.5 * (1.0 - (PI * xi).cos()), 0.5 * PI / w * (PI * xi).sin())
        }
    }

    /// Liquid fraction of the cooling (freezing) branch and its derivative.
    pub fn phi_cool(&self, t: f64) -> (f64, f64) {
        self.phi_melt(t + self.t_hyst.max(0.0))
    }

    /// Liquid fraction after a change of the temperature from `t_old` to `t` that started at the liquid
    /// fraction `phi_old`, and dφ/dT of the branch followed (0 while φ holds its value).
    pub fn branch(&self, t: f64, t_old: f64, phi_old: f64) -> (f64, f64) {
        if t >= t_old {
            let (pm, dm) = self.phi_melt(t);
            if pm >= phi_old {
                (pm, dm)
            } else {
                (phi_old, 0.0)
            }
        } else {
            let (pc, dc) = self.phi_cool(t);
            if pc <= phi_old {
                (pc, dc)
            } else {
                (phi_old, 0.0)
            }
        }
    }

    /// Initial liquid fraction at temperature `t`: the equilibrium (melting branch) value, or `x0` in
    /// [0, 1] when given (a supercooled liquid or an overheated solid) limited to what the branches allow.
    pub fn initial_phi(&self, t: f64, x0: Option<f64>) -> f64 {
        let lo = self.phi_melt(t).0;
        let hi = self.phi_cool(t).0;
        match x0 {
            Some(x) if self.t_hyst > 0.0 => x.clamp(lo, hi),
            _ => lo,
        }
    }

    /// Specific enthalpy [J/kg] relative to the solid at the solidus.
    pub fn enthalpy(&self, t: f64, phi: f64) -> f64 {
        let dt = t - self.t_sol();
        self.cp_s * dt + (self.cp_l - self.cp_s) * phi * dt + self.latent * phi
    }

    /// Tangent ∂h/∂T [J/(kg·K)] along a branch whose liquid fraction changes with `dphi` per kelvin.
    pub fn cp_tangent(&self, t: f64, phi: f64, dphi: f64) -> f64 {
        let dt = t - self.t_sol();
        self.cp_s + (self.cp_l - self.cp_s) * (phi + dt * dphi) + self.latent * dphi
    }

    /// Thermal conductivity of the partly molten material [W/(m·K)].
    pub fn k_eff(&self, phi: f64) -> f64 {
        (1.0 - phi) * self.k_s + phi * self.k_l
    }

    /// Enthalpy change [J/kg] and tangent heat capacity [J/(kg·K)] of a step from (`t_old`, `phi_old`)
    /// to the temperature `t`, with the new liquid fraction.
    pub fn step(&self, t: f64, t_old: f64, phi_old: f64) -> (f64, f64, f64) {
        let (phi, dphi) = self.branch(t, t_old, phi_old);
        let dh = self.enthalpy(t, phi) - self.enthalpy(t_old, phi_old);
        (dh, self.cp_tangent(t, phi, dphi), phi)
    }

    /// Temperature [K] at which a material of specific enthalpy `h` (no hysteresis) is: inverse of
    /// h(T, φ_melt(T)) by bisection (h is monotonic increasing).
    pub fn temperature_of_h(&self, h: f64) -> f64 {
        let mut lo = self.t_sol() - 1.0e3;
        let mut hi = self.t_liq() + 1.0e3;
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.enthalpy(mid, self.phi_melt(mid).0) < h {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Phase-change data from a unified material (`MaterialDef::pcm`), None for a material without latent
/// heat. The specific heats and conductivities are those of the solid at `t_ref` [K]; the liquid
/// values come from the phase-change data. `hyst` is the supercooling to add.
pub fn from_material(m: &crate::materials::MaterialDef, tables: &[crate::materials::TableAsset], t_ref: f64, hyst: f64) -> Option<Pcm> {
    let p = m.pcm.as_ref()?;
    let st = crate::materials::MaterialState::at_temp_k(t_ref);
    Some(Pcm {
        t_melt: p.t_melt,
        dt_mushy: p.dt_mushy,
        latent: p.latent_heat,
        cp_s: m.cp.eval(&st, tables),
        cp_l: p.cp_liquid,
        k_s: m.k_th.eval(&st, tables),
        k_l: p.k_liquid,
        t_hyst: hyst.max(0.0),
    })
}
