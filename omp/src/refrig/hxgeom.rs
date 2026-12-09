//! Tube and fin heat exchanger geometry: refrigerant inventory and refrigerant-side pressure drop.
//!
//! The refrigerant side is `circuits` parallel round tubes of inner diameter `d` and length `len` (with
//! `bends` 180° return bends per circuit and a header volume): the internal volume is
//! V = circuits·π/4·d²·len + V_header, which sets the charge (the loop's refrigerant inventory) and the
//! refrigerant mass stored in the dynamic model.
//!
//! Pressure drop of a pass, integrated along the refrigerant path of the design cycle in segments of
//! length len/n (mass flux G = ṁ/(circuits·π/4·d²), friction + return bends, momentum and gravity
//! neglected):
//!
//! * single phase (subcooled liquid, superheated vapor, supercritical gas): dp/dz = f/d·G²/(2ρ) with the
//!   Darcy factor f = 64/Re (Re < 2300), the Haaland form of Colebrook's law
//!   f = (−1.8·log10((ε/d/3.7)^1.11 + 6.9/Re))⁻² (Re > 4000) and a linear blend in between;
//! * two phase: Müller-Steinhagen and Heck (1986), (dp/dz)_tp = Γ·(1 − x)^(1/3) + B·x³ with
//!   Γ = A + 2·(B − A)·x, A the pressure gradient of the whole flow as liquid, B as vapor;
//! * return bends: K·G²/(2ρ_m) with ρ_m the homogeneous density of the segment.
//!
//! Viscosities: the correlations of the fluid library for its fluids and blends
//! ([`super::fluid::Fluid::viscosity`]); for Cantera's fluids, which have no transport data, small fits of
//! the saturated liquid and vapor (R-134a, CO2, water; a generic value for the others).

use super::fluid::{Fluid, State};
use std::f64::consts::PI;

/// Tube side geometry of a heat exchanger.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    /// parallel circuits
    pub circuits: f64,
    /// tube length per circuit [m]
    pub len: f64,
    /// inner diameter [m]
    pub d: f64,
    /// loss factor and number of return bends per circuit
    pub bend_k: f64,
    pub bends: f64,
    /// wall roughness [m]
    pub rough: f64,
    /// volume of headers and distributor [m³]
    pub header_vol: f64,
}

impl Geom {
    /// Flow cross-section of all circuits [m²].
    pub fn flow_area(&self) -> f64 {
        self.circuits.max(1.0) * 0.25 * PI * self.d * self.d
    }

    /// Internal refrigerant volume [m³].
    pub fn volume(&self) -> f64 {
        self.flow_area() * self.len + self.header_vol
    }

    /// Mass flux [kg/(m²·s)] at the mass flow `mdot` of the whole exchanger.
    pub fn mass_flux(&self, mdot: f64) -> f64 {
        mdot / self.flow_area().max(1e-12)
    }

    /// Pressure drop [Pa] of the refrigerant along `path` (pressure and enthalpy at the segment boundaries,
    /// in flow order) at the mass flow `mdot`, with the fluid `f`.
    pub fn pressure_drop(&self, f: &Fluid, path: &[(f64, f64)], mdot: f64) -> f64 {
        if path.len() < 2 || mdot <= 0.0 {
            return 0.0;
        }
        let nseg = (path.len() - 1) as f64;
        let g = self.mass_flux(mdot);
        let dz = self.len / nseg;
        let mut dp = 0.0;
        for w in path.windows(2) {
            // segment state at the midpoint enthalpy
            let st = f.state(0.5 * (w[0].0 + w[1].0), 0.5 * (w[0].1 + w[1].1));
            let (grad, rho_m) = self.gradient(f, &st, g);
            dp += grad * dz + self.bend_k * self.bends / nseg * g * g / (2.0 * rho_m.max(1e-3));
        }
        dp
    }

    /// Frictional pressure gradient [Pa/m] and the homogeneous density [kg/m³] of a state at the mass flux `g`.
    fn gradient(&self, f: &Fluid, st: &State, g: f64) -> (f64, f64) {
        if st.two_phase() {
            let sat = f.sat(st.p);
            let (rl, rv) = (1.0 / sat.vl, 1.0 / sat.vv);
            let (mu_l, mu_v) = f.sat_viscosity(sat.t).unwrap_or_else(|| viscosity(&f.name, sat.t));
            let a = single_gradient(g, rl, mu_l, self.d, self.rough);
            let b = single_gradient(g, rv, mu_v, self.d, self.rough);
            let x = st.x.clamp(0.0, 1.0);
            let gam = a + 2.0 * (b - a) * x;
            (gam * (1.0 - x).powf(1.0 / 3.0) + b * x * x * x, st.rho())
        } else {
            let mu = match f.viscosity(st.t, st.rho()) {
                Some(mu) => mu,
                None => {
                    let (mu_l, mu_v) = viscosity(&f.name, st.t);
                    if st.x <= 0.0 && st.sub { mu_l } else { mu_v }
                }
            };
            (single_gradient(g, st.rho(), mu, self.d, self.rough), st.rho())
        }
    }
}

/// Single-phase frictional pressure gradient [Pa/m] of the mass flux `g` of a fluid of density `rho` and
/// viscosity `mu` in a tube of diameter `d` and roughness `eps`.
pub fn single_gradient(g: f64, rho: f64, mu: f64, d: f64, eps: f64) -> f64 {
    let re = (g * d / mu.max(1e-9)).max(1.0);
    let turb = {
        let t = (eps / d / 3.7).powf(1.11) + 6.9 / re;
        let s = -1.8 * t.log10();
        1.0 / (s * s)
    };
    let lam = 64.0 / re;
    let f_d = if re < 2300.0 {
        lam
    } else if re > 4000.0 {
        turb
    } else {
        let w = (re - 2300.0) / 1700.0;
        (1.0 - w) * 64.0 / 2300.0 + w * turb
    };
    f_d / d * g * g / (2.0 * rho.max(1e-6))
}

/// Dynamic viscosity of the saturated liquid and vapor [Pa·s] at the temperature `t` [K].
///
/// Fits: R-134a ln μ_l = −12.265 + 1107.8/T, μ_v = 1.07e-5 + 3.25e-8·(T − 273.15) (within 4 % of the reference
/// tables from −20 to 60 °C); CO2 ln μ_l = −14.228 + 1370.7/T, μ_v = 1.45e-5 + 5e-8·(T − 273.15); water
/// μ_l = 2.414e-5·10^(247.8/(T − 140)), μ_v = 9.2e-6 + 3.7e-8·(T − 273.15); other fluids: 1.5e-4 / 8e-6.
pub fn viscosity(fluid_name: &str, t: f64) -> (f64, f64) {
    let n = fluid_name.to_ascii_lowercase();
    if n.contains("134a") {
        ((-12.265 + 1107.8 / t).exp(), (1.07e-5 + 3.25e-8 * (t - 273.15)).max(5e-6))
    } else if n.contains("744") || n.contains("carbon") {
        ((-14.228 + 1370.7 / t).exp(), (1.45e-5 + 5e-8 * (t - 273.15)).max(5e-6))
    } else if n.contains("718") || n.contains("water") {
        (2.414e-5 * 10f64.powf(247.8 / (t - 140.0).max(50.0)), (9.2e-6 + 3.7e-8 * (t - 273.15)).max(5e-6))
    } else {
        (1.5e-4, 8e-6)
    }
}
