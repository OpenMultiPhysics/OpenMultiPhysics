//! Incompressible secondary fluids (heat-transfer liquids): aqueous ethylene glycol (MEG) and propylene
//! glycol (MPG) by mass fraction, and a dielectric silicone oil (PMS1), from the polynomial fits of
//! Melinder (2010), "Properties of secondary working fluids for indirect systems", IIR, as tabulated in the
//! incompressible-liquid coefficient files of CoolProp (MIT license; see `THIRD_PARTY_NOTICES.md`).
//! Validity: T from the freezing point (solutions) or T_min up to
//! T_max = 100 °C, glycol mass fractions 0–60 %.
//!
//! Caloric properties of an incompressible liquid: h(T, p) = ∫_{T₀}^{T} c_p dT + (p − p₀)/ρ(T) and
//! s(T) = ∫_{T₀}^{T} c_p/T dT with the reference T₀ = 273.15 K, p₀ = 101325 Pa (h = s = 0); the
//! pressure term neglects the thermal expansion (error (p − p₀)·T·β/ρ, below 0.1 % of c_p·ΔT for loop
//! pressures of a few bar).

use super::coeffs::LiquidData;
use super::data::LIQUIDS;

/// Reference temperature [K] and pressure [Pa] of h and s.
pub const T_REF: f64 = 273.15;
pub const P_REF: f64 = 101325.0;

/// An incompressible liquid at a fixed composition.
#[derive(Clone, Copy, Debug)]
pub struct Liquid {
    pub data: &'static LiquidData,
    /// mass fraction of the solute (glycol) [-]; 0 for pure liquids
    pub x: f64,
}

/// Properties of a liquid at (T, p): ρ [kg/m³], c_p [J/(kg·K)], λ [W/(m·K)], η [Pa·s], h [J/kg],
/// s [J/(kg·K)], Prandtl number.
#[derive(Clone, Copy, Debug)]
pub struct LiquidProps {
    pub rho: f64,
    pub cp: f64,
    pub k: f64,
    pub mu: f64,
    pub h: f64,
    pub s: f64,
    pub pr: f64,
}

/// Ids of the liquids.
pub fn ids() -> Vec<&'static str> {
    LIQUIDS.iter().map(|l| l.name).collect()
}

/// Polynomial Σᵢ Σⱼ c[i][j]·dT^i·dx^j.
fn poly(c: &[&[f64]], dt: f64, dx: f64) -> f64 {
    let mut s = 0.0;
    for row in c.iter().rev() {
        let mut r = 0.0;
        for v in row.iter().rev() {
            r = r * dx + v;
        }
        s = s * dt + r;
    }
    s
}

impl Liquid {
    /// The liquid `name` (MEG, MPG, PMS1; also "EG", "PG", "ethylene glycol", "propylene glycol",
    /// "silicone oil") at the solute mass fraction `x` (ignored for pure liquids).
    pub fn new(name: &str, x: f64) -> Result<Liquid, String> {
        let key = name.trim().to_ascii_lowercase();
        let id = match key.as_str() {
            "meg" | "eg" | "ethylene glycol" | "ethylene glycol - water" => "MEG",
            "mpg" | "pg" | "propylene glycol" | "propylene glycol - water" => "MPG",
            "pms1" | "silicone oil" | "dielectric" => "PMS1",
            _ => return Err(format!("unknown liquid '{name}' (available: {})", ids().join(", "))),
        };
        let data = LIQUIDS.iter().find(|l| l.name == id).ok_or_else(|| format!("liquid {id} missing"))?;
        let x = if data.mixture { x } else { 0.0 };
        if data.mixture && !(x >= data.x_min && x <= data.x_max) {
            return Err(format!("{id}: mass fraction {x} outside {}–{}", data.x_min, data.x_max));
        }
        Ok(Liquid { data, x })
    }

    fn dx(&self) -> f64 {
        self.x - self.data.x_base
    }

    /// Freezing temperature [K] (solutions; the lower limit T_min for pure liquids).
    pub fn t_freeze(&self) -> f64 {
        match self.data.t_freeze {
            Some(c) => {
                let dx = self.dx();
                c.iter().rev().fold(0.0, |a, v| a * dx + v)
            }
            None => self.data.t_min,
        }
    }

    /// Checks T against the validity range.
    pub fn check(&self, t: f64) -> Result<(), String> {
        let lo = self.t_freeze().max(self.data.t_min);
        if !(t >= lo - 1e-9 && t <= self.data.t_max + 1e-9) {
            return Err(format!(
                "{} ({:.0} %): T = {t:.2} K outside {lo:.2}–{:.2} K (freezing point – upper limit)",
                self.data.name,
                100.0 * self.x,
                self.data.t_max
            ));
        }
        Ok(())
    }

    pub fn rho(&self, t: f64) -> f64 {
        poly(self.data.rho, t - self.data.t_base, self.dx())
    }

    pub fn cp(&self, t: f64) -> f64 {
        poly(self.data.cp, t - self.data.t_base, self.dx())
    }

    pub fn conductivity(&self, t: f64) -> f64 {
        poly(self.data.k, t - self.data.t_base, self.dx())
    }

    pub fn viscosity(&self, t: f64) -> f64 {
        poly(self.data.ln_mu, t - self.data.t_base, self.dx()).exp()
    }

    /// ∫_{T₀}^{T} c_p dT [J/kg] (exact for the polynomial in (T − T_base)).
    pub fn int_cp(&self, t: f64) -> f64 {
        let dx = self.dx();
        let prim = |dt: f64| -> f64 {
            let mut s = 0.0;
            for (i, row) in self.data.cp.iter().enumerate() {
                let r = row.iter().rev().fold(0.0, |a, v| a * dx + v);
                s += r * dt.powi(i as i32 + 1) / (i as f64 + 1.0);
            }
            s
        };
        prim(t - self.data.t_base) - prim(T_REF - self.data.t_base)
    }

    /// ∫_{T₀}^{T} c_p/T dT [J/(kg·K)] (8-point Gauss–Legendre on sub-intervals of at most 25 K).
    pub fn int_cp_over_t(&self, t: f64) -> f64 {
        const X: [f64; 4] = [0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363];
        const W: [f64; 4] = [0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763];
        let n = ((t - T_REF).abs() / 25.0).ceil().max(1.0) as usize;
        let h = (t - T_REF) / n as f64;
        let mut s = 0.0;
        for k in 0..n {
            let (a, b) = (T_REF + k as f64 * h, T_REF + (k + 1) as f64 * h);
            let (m, r) = (0.5 * (a + b), 0.5 * (b - a));
            for (x, w) in X.iter().zip(W.iter()) {
                for tt in [m - r * x, m + r * x] {
                    s += w * r * self.cp(tt) / tt;
                }
            }
        }
        s
    }

    /// All properties at T [K] and p [Pa].
    pub fn props(&self, t: f64, p: f64) -> Result<LiquidProps, String> {
        self.check(t)?;
        let rho = self.rho(t);
        let cp = self.cp(t);
        let k = self.conductivity(t);
        let mu = self.viscosity(t);
        Ok(LiquidProps {
            rho,
            cp,
            k,
            mu,
            h: self.int_cp(t) + (p - P_REF) / rho,
            s: self.int_cp_over_t(t),
            pr: cp * mu / k,
        })
    }

    /// Temperature [K] of specific enthalpy h [J/kg] at p [Pa] (Newton on h(T)).
    pub fn t_ph(&self, p: f64, h: f64) -> Result<f64, String> {
        let mut t = T_REF + h / self.cp(T_REF);
        for _ in 0..50 {
            let f = self.int_cp(t) + (p - P_REF) / self.rho(t) - h;
            let dt = f / self.cp(t);
            t -= dt;
            if dt.abs() < 1e-10 {
                self.check(t)?;
                return Ok(t);
            }
        }
        Err(format!("{}: T(h = {h} J/kg) did not converge", self.data.name))
    }
}
