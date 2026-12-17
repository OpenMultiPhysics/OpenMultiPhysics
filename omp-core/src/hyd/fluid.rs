//! Liquid properties of the hydraulic and coolant networks, behind the small [`LiquidModel`] trait so that a
//! tabulated or CoolProp-backed library can replace the built-in correlations without touching the solver.
//!
//! All quantities are SI: temperature [K], pressure [Pa, absolute], density [kg/m³], c_p [J/(kg·K)], thermal
//! conductivity [W/(m·K)], dynamic viscosity [Pa·s], bulk modulus [Pa].
//!
//! Built-in liquids (correlations valid for roughly 0 to 120 °C):
//! * water: Kell density, IAPWS-based c_p polynomial, Vogel viscosity, Antoine vapour pressure;
//! * ethylene glycol and propylene glycol solutions (30 and 50 % by mass) and a dielectric (e-motor / immersion)
//!   coolant (PMS1 silicone oil): ρ, c_p, k and μ from the polynomial correlations of [`crate::fluids::incomp`]
//!   (Melinder 2010, as in CoolProp) between the freezing point and 100 °C, the temperature held at those limits
//!   outside; properties at 20 °C with temperature gradients (ρ, c_p, k) and an Andrade viscosity are the
//!   fallback when a correlation does not cover the liquid; the vapour pressure follows from Raoult's law with the
//!   water mole fraction (a small floor for the oil) and the bulk modulus from the Tait relation below;
//! * an ISO VG 46 hydraulic oil and the ISO 4113 diesel calibration oil (own correlations).
//!
//! The liquid is slightly compressible: the isothermal tangent bulk modulus follows the Tait relation
//! B(p, T) = B₀(T) + k·(p − p_atm), so that the density is ρ(T, p) = ρ(T)·(1 + k·(p − p_atm)/B₀)^(1/k).
//! [`mixture_bulk`] adds entrained free gas (Wylie & Streeter, Fluid Transients), [`wave_speed`] the pipe wall
//! elasticity (Korteweg).

use crate::fluids::incomp::Liquid as Incomp;
use std::sync::Arc;

/// Atmospheric pressure [Pa].
pub const P_ATM: f64 = 101_325.0;

/// Names of the built-in liquids (choice attribute `fluid`).
pub const FLUIDS: &[&str] = &[
    "Water",
    "Ethylene glycol 30 %",
    "Ethylene glycol 50 %",
    "Propylene glycol 30 %",
    "Propylene glycol 50 %",
    "Dielectric oil",
    "Hydraulic oil ISO VG 46",
    "Diesel fuel (ISO 4113 test oil)",
];

/// Properties of a liquid at one state.
#[derive(Clone, Copy, Debug, Default)]
pub struct Props {
    pub rho: f64,
    pub cp: f64,
    pub k: f64,
    pub mu: f64,
    /// kinematic viscosity [m²/s]
    pub nu: f64,
    /// Prandtl number
    pub pr: f64,
}

/// A liquid: properties as functions of temperature [K] and absolute pressure [Pa].
pub trait LiquidModel: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &str;
    /// Density [kg/m³].
    fn rho(&self, t: f64, p: f64) -> f64;
    /// Specific heat [J/(kg·K)].
    fn cp(&self, t: f64) -> f64;
    /// Thermal conductivity [W/(m·K)].
    fn k(&self, t: f64) -> f64;
    /// Dynamic viscosity [Pa·s].
    fn mu(&self, t: f64) -> f64;
    /// Saturation (vapour) pressure [Pa].
    fn p_vap(&self, t: f64) -> f64;
    /// Isothermal tangent bulk modulus of the pure liquid [Pa].
    fn bulk(&self, t: f64, p: f64) -> f64;
    /// All properties at (t, p).
    fn props(&self, t: f64, p: f64) -> Props {
        let (rho, cp, k, mu) = (self.rho(t, p), self.cp(t), self.k(t), self.mu(t));
        Props { rho, cp, k, mu, nu: mu / rho, pr: mu * cp / k }
    }
}

/// A shared handle to a liquid.
pub type Fluid = Arc<dyn LiquidModel>;

/// The built-in liquid called `name` (one of [`FLUIDS`]).
pub fn fluid(name: &str) -> Result<Fluid, String> {
    let n = name.trim();
    let f: Fluid = match n {
        "Water" => Arc::new(Water),
        "Ethylene glycol 30 %" => Arc::new(
            Liq::glycol(n, 1034.0, 4.2e-4, 3700.0, 2.2, 0.450, 0.0009, 2.8e-3, 1.05e-3, 0.889, 2.5e9, 6.5)
                .with_correlations("MEG", 0.30),
        ),
        "Ethylene glycol 50 %" => Arc::new(
            Liq::glycol(n, 1068.0, 5.0e-4, 3300.0, 3.2, 0.385, 0.0006, 5.2e-3, 1.70e-3, 0.775, 2.9e9, 6.5)
                .with_correlations("MEG", 0.50),
        ),
        "Propylene glycol 30 %" => Arc::new(
            Liq::glycol(n, 1025.0, 4.6e-4, 3860.0, 2.6, 0.460, 0.0008, 3.2e-3, 1.10e-3, 0.908, 2.4e9, 6.5)
                .with_correlations("MPG", 0.30),
        ),
        "Propylene glycol 50 %" => Arc::new(
            Liq::glycol(n, 1040.0, 5.6e-4, 3600.0, 3.6, 0.380, 0.0007, 8.0e-3, 2.20e-3, 0.809, 2.6e9, 7.0)
                .with_correlations("MPG", 0.50),
        ),
        "Dielectric oil" => Arc::new(
            Liq::oil(n, 880.0, 7.0e-4, 1900.0, 3.6, 0.130, 1.5e-4, 10e-6, 2.7e-6, 1.5e9, 9.0)
                .with_correlations("PMS1", 0.0),
        ),
        "Hydraulic oil ISO VG 46" => {
            Arc::new(Liq::oil(n, 870.0, 7.0e-4, 1900.0, 3.6, 0.130, 1.5e-4, 46e-6, 6.8e-6, 1.6e9, 10.0))
        }
        // calibration fluid of injection equipment (ISO 4113): 826 kg/m³ at 20 °C, 2.55 mm²/s at 40 °C, 1.5 GPa
        "Diesel fuel (ISO 4113 test oil)" => {
            Arc::new(Liq::oil(n, 826.0, 8.5e-4, 2000.0, 3.6, 0.125, 1.5e-4, 2.55e-6, 1.0e-6, 1.5e9, 9.0))
        }
        other => return Err(format!("unknown liquid '{other}' (available: {})", FLUIDS.join(", "))),
    };
    Ok(f)
}

/// Water: Kell (1975) density, IAPWS-based specific heat, Vogel viscosity, Antoine vapour pressure.
#[derive(Debug)]
pub struct Water;

impl LiquidModel for Water {
    fn name(&self) -> &str {
        "Water"
    }
    fn rho(&self, t: f64, p: f64) -> f64 {
        let c = (t - 273.15).clamp(0.0, 150.0);
        let r0 = (999.83952 + 16.945176 * c - 7.9870401e-3 * c * c - 46.170461e-6 * c.powi(3)
            + 105.56302e-9 * c.powi(4)
            - 280.54253e-12 * c.powi(5))
            / (1.0 + 16.879850e-3 * c);
        tait_rho(r0, self.bulk(t, P_ATM), 6.0, p)
    }
    fn cp(&self, t: f64) -> f64 {
        // Saturated liquid water isobaric heat capacity [J/(kg·K)] from 0 to 150 °C in 10 °C steps
        // (IAPWS-95 / Wagner & Pruss 2002); avoids the >70 °C blow-up of low-T quartic fits.
        const CP_TABLE: [f64; 16] = [
            4217.6, 4192.1, 4181.8, 4178.4, 4178.5, 4180.6, 4184.3, 4189.5, 4196.3, 4205.0, 4215.9, 4228.7, 4244.4,
            4262.9, 4284.7, 4310.2,
        ];
        let c = (t - 273.15).clamp(0.0, 150.0);
        let s = c / 10.0;
        let i = (s.floor() as usize).min(CP_TABLE.len() - 2);
        let frac = s - i as f64;
        CP_TABLE[i] * (1.0 - frac) + CP_TABLE[i + 1] * frac
    }
    fn k(&self, t: f64) -> f64 {
        let c = (t - 273.15).clamp(0.0, 150.0);
        0.5706 + 1.756e-3 * c - 6.46e-6 * c * c
    }
    fn mu(&self, t: f64) -> f64 {
        2.414e-5 * 10f64.powf(247.8 / (t.clamp(250.0, 450.0) - 140.0))
    }
    fn p_vap(&self, t: f64) -> f64 {
        let c = (t - 273.15).clamp(1.0, 200.0);
        // Antoine (1 to 100 °C) in mmHg, extended smoothly above 100 °C
        133.322 * 10f64.powf(8.07131 - 1730.63 / (233.426 + c))
    }
    fn bulk(&self, t: f64, p: f64) -> f64 {
        let c = (t - 273.15).clamp(0.0, 150.0);
        let b0 = 1e9 * (1.96 + 0.0123 * c - 1.1e-4 * c * c);
        b0 + 6.0 * (p - P_ATM).max(0.0)
    }
}

/// Density with the Tait compressibility: ρ(T, p) = ρ₀·(1 + k·Δp/B₀)^(1/k), Δp = max(p − p_atm, 0).
fn tait_rho(rho0: f64, b0: f64, k: f64, p: f64) -> f64 {
    let dp = (p - P_ATM).max(0.0);
    rho0 * (1.0 + k * dp / b0).powf(1.0 / k)
}

/// Data-driven liquid: glycol solutions and oils.
#[derive(Debug, Clone)]
pub struct Liq {
    name: String,
    /// density at 20 °C [kg/m³] and its expansion coefficient [1/K]
    rho20: f64,
    beta: f64,
    /// c_p at 20 °C and its slope [J/(kg·K)], [J/(kg·K²)]
    cp20: f64,
    cp_t: f64,
    /// conductivity at 20 °C and slope [W/(m·K)], [W/(m·K²)]
    k20: f64,
    k_t: f64,
    /// Andrade viscosity μ = a·exp(b/T): constants
    mu_a: f64,
    mu_b: f64,
    /// factor on the water vapour pressure (Raoult), or a small absolute floor [Pa] for oils
    pv_factor: f64,
    pv_floor: f64,
    /// bulk modulus at 20 °C and 1 atm [Pa], its relative temperature slope [1/K] and dB/dp
    b20: f64,
    b_t: f64,
    b_p: f64,
    /// polynomial correlations (Melinder 2010, via [`crate::fluids::incomp`]) for ρ, c_p, k and μ where they cover the liquid;
    /// the fields above are then the fallback and the source of the vapour pressure and bulk modulus
    inc: Option<(Incomp, f64, f64)>,
}

impl Liq {
    /// Takes ρ(T), c_p(T), k(T) and μ(T) from the correlations of `fluids::incomp` (`name`: MEG, MPG or PMS1, solute mass
    /// fraction `x`) between its lower temperature limit and its upper one; outside it the temperature is held at the limit.
    fn with_correlations(mut self, name: &str, x: f64) -> Liq {
        if let Ok(l) = Incomp::new(name, x) {
            let lo = l.t_freeze().max(l.data.t_min) + 0.01;
            self.inc = Some((l, lo, l.data.t_max));
        }
        self
    }

    /// A glycol solution: `mu20` and `mu60` are the dynamic viscosities at 20 and 60 °C [Pa·s], `x_w` the mole fraction of water.
    fn glycol(
        name: &str,
        rho20: f64,
        beta: f64,
        cp20: f64,
        cp_t: f64,
        k20: f64,
        k_t: f64,
        mu20: f64,
        mu60: f64,
        x_w: f64,
        b20: f64,
        b_p: f64,
    ) -> Liq {
        let (t1, t2) = (293.15, 333.15);
        let mu_b = (mu20 / mu60).ln() / (1.0 / t1 - 1.0 / t2);
        let mu_a = mu20 / (mu_b / t1).exp();
        Liq {
            name: name.into(),
            rho20,
            beta,
            cp20,
            cp_t,
            k20,
            k_t,
            mu_a,
            mu_b,
            pv_factor: x_w,
            pv_floor: 0.0,
            b20,
            b_t: 0.0035,
            b_p,
            inc: None,
        }
    }

    /// An oil: `nu40` and `nu100` are the kinematic viscosities at 40 and 100 °C [m²/s].
    fn oil(
        name: &str,
        rho20: f64,
        beta: f64,
        cp20: f64,
        cp_t: f64,
        k20: f64,
        k_t: f64,
        nu40: f64,
        nu100: f64,
        b20: f64,
        b_p: f64,
    ) -> Liq {
        let (t1, t2) = (313.15, 373.15);
        let rho = |t: f64| rho20 * (1.0 - beta * (t - 293.15));
        let (mu1, mu2) = (nu40 * rho(t1), nu100 * rho(t2));
        let mu_b = (mu1 / mu2).ln() / (1.0 / t1 - 1.0 / t2);
        let mu_a = mu1 / (mu_b / t1).exp();
        Liq {
            name: name.into(),
            rho20,
            beta,
            cp20,
            cp_t,
            k20,
            k_t: -k_t,
            mu_a,
            mu_b,
            pv_factor: 0.0,
            pv_floor: 10.0,
            b20,
            b_t: 0.0045,
            b_p,
            inc: None,
        }
    }
}

impl LiquidModel for Liq {
    fn name(&self) -> &str {
        &self.name
    }
    fn rho(&self, t: f64, p: f64) -> f64 {
        let r0 = match &self.inc {
            Some((l, lo, hi)) => l.rho(t.clamp(*lo, *hi)),
            None => self.rho20 * (1.0 - self.beta * (t.clamp(240.0, 450.0) - 293.15)),
        };
        tait_rho(r0, self.bulk(t, P_ATM), self.b_p, p)
    }
    fn cp(&self, t: f64) -> f64 {
        match &self.inc {
            Some((l, lo, hi)) => l.cp(t.clamp(*lo, *hi)),
            None => self.cp20 + self.cp_t * (t.clamp(240.0, 450.0) - 293.15),
        }
    }
    fn k(&self, t: f64) -> f64 {
        match &self.inc {
            Some((l, lo, hi)) => l.conductivity(t.clamp(*lo, *hi)).max(0.05),
            None => (self.k20 + self.k_t * (t.clamp(240.0, 450.0) - 293.15)).max(0.05),
        }
    }
    fn mu(&self, t: f64) -> f64 {
        match &self.inc {
            Some((l, lo, hi)) => l.viscosity(t.clamp(*lo, *hi)),
            None => self.mu_a * (self.mu_b / t.clamp(240.0, 450.0)).exp(),
        }
    }
    fn p_vap(&self, t: f64) -> f64 {
        (self.pv_factor * Water.p_vap(t)).max(self.pv_floor)
    }
    fn bulk(&self, t: f64, p: f64) -> f64 {
        let b0 = self.b20 * (1.0 - self.b_t * (t.clamp(240.0, 450.0) - 293.15)).max(0.3);
        b0 + self.b_p * (p - P_ATM).max(0.0)
    }
}

/// Effective bulk modulus [Pa] of a liquid with entrained free gas: 1/B = (1 − α)/B_l + α/(γ·p), with the
/// free-gas volume fraction α = α₀·(p₀/p)^(1/γ) at pressure `p` (`alpha0` at `p0`, polytropic exponent `gamma`:
/// 1 isothermal, 1.4 for fast transients).
pub fn mixture_bulk(b_liquid: f64, p: f64, alpha0: f64, p0: f64, gamma: f64) -> f64 {
    if alpha0 <= 0.0 {
        return b_liquid;
    }
    let p = p.max(1.0);
    let a = (alpha0 * (p0 / p).powf(1.0 / gamma)).clamp(0.0, 0.99);
    1.0 / ((1.0 - a) / b_liquid + a / (gamma * p))
}

/// Pressure wave speed [m/s] in a liquid of bulk modulus `b` and density `rho` in a pipe of inner diameter `d`,
/// wall Young's modulus `e_wall` [Pa], wall thickness `t_wall` [m] and support factor `c1` (Korteweg / Wylie:
/// 1 − ν²/… anchored thin-walled: `1 − ν²`; anchored at one end only: `1 − ν/2`). A rigid pipe is `e_wall = INFINITY`.
pub fn wave_speed(b: f64, rho: f64, d: f64, e_wall: f64, t_wall: f64, c1: f64) -> f64 {
    let wall = if e_wall.is_finite() && e_wall > 0.0 && t_wall > 0.0 { b * d * c1 / (e_wall * t_wall) } else { 0.0 };
    (b / rho / (1.0 + wall)).sqrt()
}

/// Effective tangent bulk modulus [Pa] of a liquid whose gas dissolves with pressure (Henry equilibrium): per unit
/// liquid volume the free gas, as a normal volume at `p0`, is θ_f(p) = max(θ_tot − α_B·p/p₀, 0) with the total gas
/// θ_tot = `theta_free0` + α_B·`p_sat`/p₀ (free gas at p₀ plus the gas dissolved at the saturation pressure
/// `p_sat`) and the Bunsen coefficient α_B (`bunsen`). The free gas occupies V_g = θ_f·(p₀/p)^(1/γ), so that
///
/// ```text
///   1/K_e = (1/K_l − dV_g/dp)/(1 + V_g),   dV_g/dp = −(α_B/p₀)·(p₀/p)^(1/γ) − V_g/(γ·p)   (θ_f > 0)
/// ```
///
/// Above the critical pressure p_c = p₀·θ_tot/α_B all gas is dissolved and K_e = K_l. Low-pressure model of the
/// family compared by Gholizadeh, Burton & Schoenau ("Fluid bulk modulus: comparison of low pressure models",
/// Int. J. Fluid Power 13(1), 2012); with α_B = 0 it is the free-gas model of [`mixture_bulk`] for small fractions.
pub fn henry_bulk(b_liquid: f64, p: f64, theta_free0: f64, bunsen: f64, p_sat: f64, p0: f64, gamma: f64) -> f64 {
    let p = p.max(1.0);
    let theta_tot = theta_free0.max(0.0) + bunsen.max(0.0) * p_sat / p0;
    let theta_f = (theta_tot - bunsen.max(0.0) * p / p0).max(0.0);
    if theta_f <= 0.0 {
        return b_liquid;
    }
    let x = (p0 / p).powf(1.0 / gamma);
    let vg = theta_f * x;
    let dvg = -bunsen.max(0.0) / p0 * x - vg / (gamma * p);
    (1.0 + vg) / (1.0 / b_liquid - dvg)
}
