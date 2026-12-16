//! AHRI Standard 540 compressor performance map: ten-coefficient bicubic polynomials of the saturated
//! suction (evaporating) temperature T_s and the saturated discharge (condensing) temperature T_d, one
//! for the refrigerant mass flow and one for the electric / shaft power, as published by manufacturers
//! for positive-displacement compressors at a rated speed and suction superheat:
//!
//! X = C₁ + C₂·T_s + C₃·T_d + C₄·T_s² + C₅·T_s·T_d + C₆·T_d² + C₇·T_s³ + C₈·T_d·T_s² + C₉·T_s·T_d² + C₁₀·T_d³
//!
//! The temperatures are dew-point temperatures of the suction and discharge pressure. Two unit sets: SI
//! (°C, kg/s, W) and the imperial set of the standard (°F, lb/h, W). Capacity follows from the mass flow
//! and the enthalpy difference of the cycle, so only the two polynomials are needed.
//!
//! Operation away from the rated point:
//!
//! * speed: ṁ and power scale with n/n_rated (positive displacement, same pressure ratio);
//! * suction state: the map is for the rated superheat. At another suction density the mass flow is
//!   corrected with the standard factor ṁ = ṁ_map·[1 + F·(ρ_suc/ρ_map − 1)], F = 0.75 (Dabiri and Rice),
//!   and the power with the same ratio (the specific work at the pressure ratio is that of the map);
//! * `scale` multiplies both polynomials (a larger or smaller compressor of the same family).
//!
//! The discharge enthalpy follows from the energy balance of the gas: h_d = h_s + (1 − f_loss)·P/ṁ with
//! the shell heat loss fraction f_loss of the compressor.

use super::fluid::{Fluid, State};

/// Number of coefficients of one polynomial.
pub const NC: usize = 10;

/// Default coefficients of the mass flow (SI: °C → kg/s): a synthetic R-134a map of a 10 cm³ compressor at
/// 3000 rpm and 11.1 K suction superheat, least-squares fitted to a displacement compressor model
/// (η_v = 0.95·(1 − 0.04·(π^(1/1.1) − 1)), η_is = 0.65) over T_s −20…15 °C, T_d 30…65 °C (error < 0.1 % in flow).
pub const DEFAULT_MDOT: [f64; NC] = [
    6.305808e-03,
    2.318128e-04,
    -7.910862e-06,
    3.488435e-06,
    -1.520514e-08,
    -1.154002e-07,
    2.644151e-08,
    -8.053730e-10,
    -3.772888e-10,
    -4.248504e-10,
];
/// Default coefficients of the power (SI: °C → W) of the same compressor (error < 1 %).
pub const DEFAULT_POWER: [f64; NC] = [
    -1.824120e+00,
    -8.305052e+00,
    8.206258e+00,
    -2.562375e-01,
    3.035041e-01,
    -2.601095e-02,
    -2.053272e-03,
    3.340171e-03,
    -3.179596e-04,
    -1.441414e-04,
];

/// Parses ten coefficients from a text (separated by commas, semicolons, spaces or line breaks).
pub fn parse_coeffs(text: &str) -> Result<[f64; NC], String> {
    let v: Result<Vec<f64>, _> = text
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>())
        .collect();
    let v = v.map_err(|e| format!("not a number in the coefficient list ({e})"))?;
    if v.len() != NC {
        return Err(format!("{} coefficients given, an AHRI 540 polynomial has {NC}", v.len()));
    }
    let mut c = [0.0; NC];
    c.copy_from_slice(&v);
    Ok(c)
}

/// Evaluates the ten-coefficient polynomial at (`ts`, `td`).
pub fn poly(c: &[f64; NC], ts: f64, td: f64) -> f64 {
    c[0] + c[1] * ts
        + c[2] * td
        + c[3] * ts * ts
        + c[4] * ts * td
        + c[5] * td * td
        + c[6] * ts * ts * ts
        + c[7] * td * ts * ts
        + c[8] * ts * td * td
        + c[9] * td * td * td
}

/// A compressor map.
#[derive(Clone, Debug)]
pub struct Map {
    /// coefficients of the mass flow and of the power, in the units of `imperial`
    pub mdot: [f64; NC],
    pub power: [f64; NC],
    /// coefficients in °F and lb/h (the standard's imperial set), else °C and kg/s
    pub imperial: bool,
    /// speed of the map [rpm]
    pub n_rated: f64,
    /// suction superheat of the map [K]
    pub superheat: f64,
    /// correct the flow for the suction density
    pub correct: bool,
    /// density correction factor F
    pub f_corr: f64,
    /// capacity scale of both polynomials
    pub scale: f64,
}

impl Map {
    /// Mass flow [kg/s] and power [W] of the map at the saturated suction and discharge temperatures [K],
    /// at the rated speed and superheat (polynomial values below zero are cut to zero).
    pub fn rated(&self, ts: f64, td: f64) -> (f64, f64) {
        let (s, d) = if self.imperial {
            ((ts - 273.15) * 1.8 + 32.0, (td - 273.15) * 1.8 + 32.0)
        } else {
            (ts - 273.15, td - 273.15)
        };
        let m = poly(&self.mdot, s, d) * if self.imperial { 0.453_592_37 / 3600.0 } else { 1.0 };
        let p = poly(&self.power, s, d);
        (m.max(0.0) * self.scale, p.max(0.0) * self.scale)
    }

    /// Mass flow [kg/s] and power [W] at the speed `n` [rpm] and suction state `suc`, discharge pressure `p_d` [Pa].
    pub fn at(&self, f: &Fluid, suc: &State, p_d: f64, n: f64) -> (f64, f64) {
        let ts = f.tsat(suc.p);
        let td = f.tsat(p_d.min(0.999 * f.pc));
        let (m, p) = self.rated(ts, td);
        let speed = n / self.n_rated.max(1.0);
        let r = if self.correct {
            // suction density of the map: saturated vapor at the suction pressure plus the rated superheat
            let rho_map = f.state(suc.p, f.h_pt(suc.p, ts + self.superheat)).rho();
            1.0 + self.f_corr * (suc.rho() / rho_map.max(1e-9) - 1.0)
        } else {
            1.0
        };
        let r = r.max(0.0);
        (m * speed * r, p * speed * r)
    }
}
