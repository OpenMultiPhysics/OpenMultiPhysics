//! Moist-air psychrometrics (ASHRAE Handbook of Fundamentals, chapter 1): saturation pressure of water
//! vapor over liquid water and over ice (Hyland and Wexler), humidity ratio, relative humidity,
//! enthalpy, specific volume, dew / frost point and thermodynamic wet-bulb temperature.
//!
//! Conventions: temperatures in kelvin, pressures in pascal, humidity ratio `w` [kg water vapor per
//! kg dry air], specific enthalpy `h` [J per kg of dry air]. Moist air is an ideal-gas mixture of dry
//! air and water vapor; the relative humidity is the ratio of the vapor pressure to the saturation
//! pressure of the pure phase, φ = p_w / p_ws. The enhancement factor of the saturation pressure of
//! the mixture (f_s ≈ 1.0044 at atmospheric pressure) is not applied, so saturation humidity ratios
//! are up to 0.45 % below the tables of the handbook (ASHRAE Table 2: W_s(20 °C) = 0.014758, here
//! 0.014696), and the water-vapor saturation pressures agree with the tables to 1e-4.
//!
//! Governing relations:
//!
//! * p_w = p·w / (ε + w), w = ε·p_w / (p − p_w), ε = 0.621945 (ratio of the molar masses of water
//!   and dry air);
//! * h = c_pa·t + w·(h_g0 + c_pv·t), t in °C, c_pa = 1006, c_pv = 1860 J/(kg·K), h_g0 = 2.501e6 J/kg;
//! * v = R_da·T·(1 + 1.607858·w)/p per kg of dry air, ρ = (1 + w)/v;
//! * thermodynamic wet-bulb temperature t* from the adiabatic saturation balance
//!   w = ((h_g0 − 2326·t*)·w_s(t*) − c_pa·(t − t*)) / (h_g0 + c_pv·t − 4186·t*) (over water; over
//!   ice the sublimation enthalpy 2.830e6 − 240·t* and the specific heat 2100 J/(kg·K) of ice).

/// Triple point of water [K]: the saturation pressure switches from ice to liquid water here.
pub const T_TRIPLE: f64 = 273.16;
/// 0 °C [K].
pub const T_ZERO: f64 = 273.15;
/// Standard atmospheric pressure [Pa].
pub const P_STD: f64 = 101_325.0;
/// Ratio of the molar masses of water and dry air.
pub const EPS: f64 = 0.621945;
/// Gas constant of dry air [J/(kg·K)].
pub const R_DA: f64 = 287.042;
/// Specific heat of dry air and of water vapor [J/(kg·K)].
pub const CP_DA: f64 = 1006.0;
pub const CP_V: f64 = 1860.0;
/// Enthalpy of saturated water vapor at 0 °C [J/kg].
pub const H_G0: f64 = 2.501e6;
/// Latent heat of condensation at 0 °C [J/kg] and of sublimation (frost formation) [J/kg].
pub const H_FG0: f64 = 2.501e6;
pub const H_SG: f64 = 2.834e6;
/// Latent heat of fusion of ice [J/kg].
pub const H_IF: f64 = 333.55e3;
/// Specific heat of liquid water and of ice [J/(kg·K)].
pub const CP_W: f64 = 4186.0;
pub const CP_ICE: f64 = 2100.0;

/// Saturation pressure of water vapor over liquid water [Pa], 273.15 K ≤ T ≤ 473.15 K (ASHRAE eq. 5).
pub fn p_ws_water(t: f64) -> f64 {
    let t = t.clamp(T_ZERO, 473.15);
    const C8: f64 = -5.800_220_6e3;
    const C9: f64 = 1.391_499_3;
    const C10: f64 = -4.864_023_9e-2;
    const C11: f64 = 4.176_476_8e-5;
    const C12: f64 = -1.445_209_3e-8;
    const C13: f64 = 6.545_967_3;
    (C8 / t + C9 + C10 * t + C11 * t * t + C12 * t * t * t + C13 * t.ln()).exp()
}

/// Saturation pressure of water vapor over ice [Pa], 173.15 K ≤ T ≤ 273.15 K (ASHRAE eq. 6).
pub fn p_ws_ice(t: f64) -> f64 {
    let t = t.clamp(173.15, T_ZERO + 0.01);
    const C1: f64 = -5.674_535_9e3;
    const C2: f64 = 6.392_524_7;
    const C3: f64 = -9.677_843e-3;
    const C4: f64 = 6.221_570_1e-7;
    const C5: f64 = 2.074_782_5e-9;
    const C6: f64 = -9.484_024e-13;
    const C7: f64 = 4.163_501_9;
    (C1 / t + C2 + C3 * t + C4 * t * t + C5 * t * t * t + C6 * t.powi(4) + C7 * t.ln()).exp()
}

/// Saturation pressure over ice below the triple point and over liquid water above it [Pa].
pub fn p_ws(t: f64) -> f64 {
    if t < T_TRIPLE {
        p_ws_ice(t)
    } else {
        p_ws_water(t)
    }
}

/// Humidity ratio from the vapor pressure `pw` at total pressure `p`.
pub fn w_from_pw(pw: f64, p: f64) -> f64 {
    let pw = pw.clamp(0.0, 0.999 * p);
    EPS * pw / (p - pw)
}

/// Vapor pressure [Pa] of air of humidity ratio `w` at total pressure `p`.
pub fn pw_from_w(w: f64, p: f64) -> f64 {
    p * w.max(0.0) / (EPS + w.max(0.0))
}

/// Saturation humidity ratio at temperature `t` and pressure `p` (over ice below the triple point).
pub fn w_sat(t: f64, p: f64) -> f64 {
    w_from_pw(p_ws(t), p)
}

/// Humidity ratio at relative humidity `rh` (0…1).
pub fn w_from_rh(t: f64, rh: f64, p: f64) -> f64 {
    w_from_pw(rh.max(0.0) * p_ws(t), p)
}

/// Relative humidity of air of humidity ratio `w` at temperature `t` (above 1: supersaturated).
pub fn rh_from_w(t: f64, w: f64, p: f64) -> f64 {
    pw_from_w(w, p) / p_ws(t)
}

/// Specific enthalpy [J per kg of dry air].
pub fn enthalpy(t: f64, w: f64) -> f64 {
    let tc = t - T_ZERO;
    CP_DA * tc + w * (H_G0 + CP_V * tc)
}

/// Dry-bulb temperature [K] of air of enthalpy `h` and humidity ratio `w`.
pub fn t_from_h_w(h: f64, w: f64) -> f64 {
    (h - w * H_G0) / (CP_DA + CP_V * w) + T_ZERO
}

/// Specific volume per kg of dry air [m³/kg].
pub fn specific_volume(t: f64, w: f64, p: f64) -> f64 {
    R_DA * t * (1.0 + 1.607_858 * w.max(0.0)) / p
}

/// Density of the moist air [kg/m³] (mass of dry air and vapor per volume).
pub fn density(t: f64, w: f64, p: f64) -> f64 {
    (1.0 + w.max(0.0)) / specific_volume(t, w, p)
}

/// Specific heat of moist air per kg of dry air [J/(kg·K)].
pub fn cp_moist(w: f64) -> f64 {
    CP_DA + CP_V * w.max(0.0)
}

/// Latent heat [J/kg] released by vapor that condenses (above 0 °C) or deposits as frost (below) on a
/// surface at temperature `t_surface` [K].
pub fn latent_heat(t_surface: f64) -> f64 {
    if t_surface < T_TRIPLE {
        H_SG
    } else {
        H_FG0 - 2326.0 * (t_surface - T_ZERO)
    }
}

/// Dew point (above the triple point) or frost point (below) [K]: the temperature at which the
/// saturation pressure equals the vapor pressure of the air.
pub fn dew_point(w: f64, p: f64) -> f64 {
    let pw = pw_from_w(w, p).max(1e-3);
    let (mut lo, mut hi) = (173.15, 473.15);
    if pw <= p_ws(lo) {
        return lo;
    }
    if pw >= p_ws(hi) {
        return hi;
    }
    // p_ws increases monotonically with the temperature
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if p_ws(mid) < pw {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Thermodynamic wet-bulb temperature [K] of air at dry-bulb temperature `t`, humidity ratio `w` and
/// pressure `p` (adiabatic saturation; equals the dry bulb at saturation).
pub fn wet_bulb(t: f64, w: f64, p: f64) -> f64 {
    let t_dp = dew_point(w, p).min(t);
    if w_sat(t, p) <= w {
        return t;
    }
    // humidity ratio the adiabatic saturation balance gives for a wet bulb `ts`
    let w_calc = |ts: f64| -> f64 {
        let tc = t - T_ZERO;
        let tsc = ts - T_ZERO;
        let ws = w_sat(ts, p);
        if ts >= T_TRIPLE {
            ((H_G0 - 2326.0 * tsc) * ws - CP_DA * (tc - tsc)) / (H_G0 + CP_V * tc - CP_W * tsc)
        } else {
            ((2.830e6 - 240.0 * tsc) * ws - CP_DA * (tc - tsc)) / (2.830e6 + CP_V * tc - CP_ICE * tsc)
        }
    };
    let (mut lo, mut hi) = (t_dp, t);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if w_calc(mid) < w {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// A moist-air state: dry-bulb temperature [K], humidity ratio [kg/kg], pressure [Pa].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moist {
    pub t: f64,
    pub w: f64,
    pub p: f64,
}

impl Moist {
    /// State at relative humidity `rh` (0…1).
    pub fn from_rh(t: f64, rh: f64, p: f64) -> Moist {
        Moist { t, w: w_from_rh(t, rh, p), p }
    }
    pub fn rh(&self) -> f64 {
        rh_from_w(self.t, self.w, self.p)
    }
    pub fn h(&self) -> f64 {
        enthalpy(self.t, self.w)
    }
    pub fn dew_point(&self) -> f64 {
        dew_point(self.w, self.p)
    }
    pub fn wet_bulb(&self) -> f64 {
        wet_bulb(self.t, self.w, self.p)
    }
    pub fn density(&self) -> f64 {
        density(self.t, self.w, self.p)
    }
}
