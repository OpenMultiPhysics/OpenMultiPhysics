//! Moist-air side of an evaporator coil: sensible and latent heat, condensation, frost growth, its
//! effect on the coil (conductive resistance of the frost layer, blockage of the fin gaps and the
//! fall of the air flow along the fan curve) and defrost.
//!
//! # Wet-coil model (Lewis number 1, enthalpy potential)
//!
//! For air at dry-bulb temperature T_a and humidity ratio W entering a coil segment whose refrigerant
//! is at T_r, the heat of the segment follows the enthalpy potential of the air over its surface:
//!
//! Q = k·[(T_a − T_r) + (h_lat/c_p)·max(0, W − W_s(T_s))],
//!
//! with k = ε·C_min the effectiveness-based conductance of the dry coil ([`super::cycle::Hx`], the
//! ε-NTU march), c_p the specific heat of the air, h_lat the latent heat of condensation (2.501e6 J/kg
//! at 0 °C) or of frost formation (2.834e6 J/kg) and W_s(T_s) the saturation humidity ratio at the
//! temperature T_s of the surface (over ice below 0 °C, [`crate::psychro`]). The latent part of Q is
//! Q_lat = k·(h_lat/c_p)·ΔW and condenses ṁ_w = Q_lat/h_lat of water (or deposits it as frost): the
//! outlet humidity ratio of the air is W − ṁ_w/ṁ_air, a surface that stays above the dew point of the
//! air removes sensible heat only. The air in contact with the coil is not brought to saturation (the
//! non-equilibrium, contact-factor treatment: the fraction ε of the air reaches the surface state, the
//! rest bypasses it), so the outlet air is generally not saturated.
//!
//! The surface temperature follows from the heat flux through the resistance between the surface and
//! the refrigerant (the wall and refrigerant film, R_r = (1 − a)/UA₀, and the frost, R_f = δ/(k_f·A)):
//! T_s = T_r + Q·(R_r + R_f). Q depends on T_s through W_s, so T_s is the root of the monotonic
//! function Ψ(T_s) = T_r + Q(T_s)/UA_fr − T_s in [T_r, T_a] (bisection), UA_fr = 1/(R_r + R_f).
//!
//! The refrigerant gets the total Q, the heat node of the air only the sensible part: the latent heat
//! comes with the moisture of the entering air (relative humidity given as a function of time).
//!
//! # Frost layer
//!
//! * mass per surface area M [kg/m²]: dM/dt = ṁ_frost/A_air, ṁ_frost = Q_lat/h_sg when the surface is
//!   below 0 °C (above: the condensate drains off);
//! * density (Hayashi et al. 1977) ρ_f = 650·exp(0.277·T_fs[°C]) at the frost surface temperature T_fs,
//!   limited to [ρ_min, ρ_max]; thickness δ = M/ρ_f (mass is conserved exactly);
//! * conductivity (Lee et al. 1997) k_f = 0.132 + 3.13e-4·ρ_f + 1.6e-7·ρ_f² [W/(m·K)];
//! * UA = 1/(1/UA₀ + δ/(k_f·A_air));
//! * blockage: free-flow fraction θ = max(θ_min, 1 − 2δ/s) of the fin gap s; the coil pressure drop
//!   rises as θ^(−m) against a quadratic fan curve, so the flow ratio is
//!   r_Q = (a·θ^(−m) + 1 − a)^(−1/2) with a the share of the fan's shut-off pressure the clean coil uses.
//!
//! # Defrost
//!
//! An electric heater of power P_h melts the frost with the compressor (optionally) and the fan
//! stopped: dM/dt = −η_h·P_h/(h_if + c_ice·(0 °C − T_fs))/A_air, the melt water drains. It starts on a
//! timer (every interval) or when the air flow ratio has fallen below a limit, and ends when the frost
//! is gone or after a time limit.

use super::cycle::{Hx, Sec};
use crate::model::FnSpec;
use crate::params::P;
use crate::psychro;

/// Hayashi density of frost [kg/m³] at the surface temperature `t_fs` [K], within [rho_min, rho_max].
pub fn frost_density(t_fs: f64, rho_min: f64, rho_max: f64) -> f64 {
    (650.0 * (0.277 * (t_fs - psychro::T_ZERO).min(0.0)).exp()).clamp(rho_min, rho_max.max(rho_min))
}

/// Lee conductivity of frost [W/(m·K)] of the density `rho` [kg/m³].
pub fn frost_conductivity(rho: f64) -> f64 {
    0.132 + 3.13e-4 * rho + 1.6e-7 * rho * rho
}

/// Air flow ratio along the fan curve for the free-flow fraction `theta`: r_Q = (a·θ^(−m) + 1 − a)^(−1/2).
pub fn flow_ratio(theta: f64, a_share: f64, m_exp: f64) -> f64 {
    (a_share * theta.max(1e-6).powf(-m_exp) + 1.0 - a_share).max(1e-6).powf(-0.5)
}

/// Moist-air data of a coil that the heat exchanger march needs.
#[derive(Clone, Copy, Debug)]
pub struct Moist {
    /// humidity ratio of the entering air [kg/kg]
    pub w_in: f64,
    /// air pressure [Pa]
    pub p: f64,
    /// specific heat of the air [J/(kg·K)] (the secondary specific heat of the evaporator)
    pub cp: f64,
    /// conductance between the coil surface and the refrigerant (wall, refrigerant film and frost) of the
    /// whole coil [W/K]
    pub ua_fr: f64,
}

impl Moist {
    /// Latent heat [J/kg] of the moisture that leaves the air at a surface at `t_s` [K]: frost formation
    /// below the triple point, condensation above.
    pub fn h_lat(t_s: f64) -> f64 {
        psychro::latent_heat(t_s)
    }

    /// Latent potential [K] (the term (h_lat/c_p)·ΔW added to the temperature difference of air and
    /// refrigerant) and the surface temperature [K] of a segment, which is `1/n` of the coil, for air at `t_a`,
    /// refrigerant at `t_r` and a dry conductance `k` [W/K] of the segment.
    pub fn wet(&self, t_a: f64, t_r: f64, k: f64, n: f64) -> (f64, f64) {
        let dry = t_a - t_r;
        if dry <= 0.0 || k <= 0.0 || self.cp <= 0.0 {
            return (0.0, t_r);
        }
        let dw = |t: f64| (self.w_in - psychro::w_sat(t, self.p)).max(0.0);
        // even at the coldest possible surface (the refrigerant) there is no moisture to remove
        if dw(t_r) <= 0.0 {
            return (0.0, t_r + k * dry / (self.ua_fr / n.max(1.0)).max(1e-9));
        }
        let ua = (self.ua_fr / n.max(1.0)).max(1e-9);
        let lam = |t: f64| Self::h_lat(t) / self.cp;
        let psi = |t: f64| t_r + k * (dry + lam(t) * dw(t)) / ua - t;
        let (mut lo, mut hi) = (t_r, t_a);
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            if psi(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t_s = 0.5 * (lo + hi);
        (lam(t_s) * dw(t_s), t_s)
    }
}

/// Defrost strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Defrost {
    Off,
    Timed,
    Demand,
}

/// Moist-air coil attached to one evaporator of a loop.
#[derive(Clone, Debug)]
pub struct CoilRt {
    pub comp: String,
    /// heat exchanger of the loop the coil sits on
    pub hx: usize,
    rh: FnSpec,
    p_atm: f64,
    area: f64,
    gap: f64,
    air_frac: f64,
    a_share: f64,
    m_exp: f64,
    theta_min: f64,
    frost_on: bool,
    rho_min: f64,
    rho_max: f64,
    defrost: Defrost,
    t_interval: f64,
    flow_min: f64,
    p_heater: f64,
    eta_heater: f64,
    t_max: f64,
    stop_comp: bool,
    /// dry conductance of the clean coil [W/K] and the specific heat of its air [J/(kg·K)]
    ua0: f64,
    cp: f64,
    // state
    /// frost mass per area [kg/m²], density [kg/m³], surface temperature [K]
    pub mass: f64,
    pub rho_f: f64,
    pub t_fs: f64,
    pub flow_ratio: f64,
    pub ua_ratio: f64,
    pub thickness: f64,
    pub defrosting: bool,
    t_since: f64,
    t_def: f64,
    // last step
    q_lat: f64,
    q_sens: f64,
    w_in: f64,
    w_out: f64,
    rh_in: f64,
    t_dew: f64,
    heater: f64,
    // totals
    m_removed: f64,
    m_drained: f64,
    e_heater: f64,
}

impl CoilRt {
    /// Coil of the component `p` on heat exchanger `hx` whose clean dry conductance is `ua0` [W/K] and air
    /// specific heat `cp` [J/(kg·K)].
    pub fn new(p: &P, hx: usize, ua0: f64, cp: f64) -> Result<CoilRt, String> {
        let name = p.comp.name.clone();
        let e = |m: String| format!("{name}: {m}");
        let defrost = match p.choice("defrost").as_str() {
            d if d == crate::thermal_net::DEFROST[1] => Defrost::Timed,
            d if d == crate::thermal_net::DEFROST[2] => Defrost::Demand,
            _ => Defrost::Off,
        };
        let mut c = CoilRt {
            comp: name.clone(),
            hx,
            rh: p.func("rh"),
            p_atm: p.num("p_atm").map_err(&e)?.max(1e3),
            area: p.num("area").map_err(&e)?.max(1e-6),
            gap: p.num("gap").map_err(&e)?.max(1e-3) * 1e-3,
            air_frac: p.num("air_frac").map_err(&e)?.clamp(0.0, 1.0),
            a_share: p.num("dp_share").map_err(&e)?.clamp(0.0, 0.99),
            m_exp: p.num("exp_block").map_err(&e)?.max(0.1),
            theta_min: p.num("theta_min").map_err(&e)?.clamp(1e-3, 1.0),
            frost_on: p.boolean("frost"),
            rho_min: p.num("rho_min").map_err(&e)?.max(1.0),
            rho_max: p.num("rho_max").map_err(&e)?.max(1.0),
            defrost,
            t_interval: p.num("t_interval").map_err(&e)?.max(1.0),
            flow_min: p.num("flow_min").map_err(&e)?.clamp(0.01, 1.0),
            p_heater: p.num("p_heater").map_err(&e)?.max(0.0),
            eta_heater: p.num("eta_heater").map_err(&e)?.clamp(0.01, 1.0),
            t_max: p.num("t_max").map_err(&e)?.max(1.0),
            stop_comp: p.boolean("stop_comp"),
            ua0,
            cp,
            mass: p.num("frost0").map_err(&e)?.max(0.0),
            rho_f: 0.0,
            t_fs: psychro::T_ZERO,
            flow_ratio: 1.0,
            ua_ratio: 1.0,
            thickness: 0.0,
            defrosting: false,
            t_since: 0.0,
            t_def: 0.0,
            q_lat: 0.0,
            q_sens: 0.0,
            w_in: 0.0,
            w_out: 0.0,
            rh_in: 0.0,
            t_dew: psychro::T_ZERO,
            heater: 0.0,
            m_removed: 0.0,
            m_drained: 0.0,
            e_heater: 0.0,
        };
        c.rho_f = c.rho_min.max(100.0).min(c.rho_max);
        Ok(c)
    }

    /// Whether the compressor of the loop is held off by the defrost.
    pub fn holds_compressor(&self) -> bool {
        self.defrosting && self.stop_comp
    }

    /// Frost thickness [m], free-flow fraction and the resulting flow and conductance ratios of the
    /// present frost mass.
    fn geometry(&mut self) {
        let rho = self.rho_f.max(1.0);
        self.thickness = self.mass / rho;
        let theta = (1.0 - 2.0 * self.thickness / self.gap).max(self.theta_min);
        self.flow_ratio = flow_ratio(theta, self.a_share, self.m_exp);
        let r_f = self.r_frost();
        self.ua_ratio = 1.0 / (1.0 + self.ua0 * r_f);
    }

    /// Conductive resistance of the frost layer of the whole coil [K/W].
    fn r_frost(&self) -> f64 {
        if self.mass <= 0.0 {
            return 0.0;
        }
        self.thickness / (frost_conductivity(self.rho_f) * self.area)
    }

    /// Before the cycle solve at time `t`: puts the humidity and the frost effects on the heat exchanger
    /// (`hx.t_sec` is already set).
    pub fn pre(&mut self, hx: &mut Hx, t: f64) {
        self.geometry();
        let rh = self.rh.eval(t).clamp(0.0, 1.0);
        self.rh_in = rh;
        self.w_in = psychro::w_from_rh(hx.t_sec, rh, self.p_atm);
        self.t_dew = psychro::dew_point(self.w_in, self.p_atm);
        let r_f = self.r_frost();
        hx.ua = 1.0 / (1.0 / self.ua0.max(1e-9) + r_f);
        let r_r = (1.0 - self.air_frac) / self.ua0.max(1e-9);
        hx.moist = Some(Moist { w_in: self.w_in, p: self.p_atm, cp: self.cp, ua_fr: 1.0 / (r_r + r_f).max(1e-12) });
        if self.defrosting {
            hx.fan_now = 0.0;
        } else {
            hx.fan_now *= self.flow_ratio;
        }
    }

    /// After the cycle solve over a step of `dt` seconds (0: initial state or a static iteration, nothing
    /// accumulates). `exchanging`: the coil takes heat (compressor running or the dynamic loop alive).
    pub fn post(&mut self, hx: &Hx, dt: f64, exchanging: bool) {
        let c_air = match hx.sec {
            Sec::Stream { c, .. } => c * hx.fan_now,
            Sec::Wall => 0.0,
        };
        let (q_tot, q_lat) = if exchanging { (hx.q, hx.q_lat.max(0.0)) } else { (0.0, 0.0) };
        self.q_lat = q_lat;
        self.q_sens = q_tot - q_lat;
        let m_air = if self.cp > 0.0 { c_air / self.cp } else { 0.0 };
        // representative surface temperature of the coil at the evaporating temperature
        if let (Some(out), true) = (hx.out, q_lat > 0.0) {
            let m = Moist {
                w_in: self.w_in,
                p: self.p_atm,
                cp: self.cp,
                ua_fr: 1.0 / ((1.0 - self.air_frac) / self.ua0.max(1e-9) + self.r_frost()).max(1e-12),
            };
            self.t_fs = m.wet(hx.t_sec, out.tsat, hx.g, 1.0).1;
        }
        let h_lat = Moist::h_lat(self.t_fs);
        let m_dep = q_lat / h_lat.max(1.0);
        self.w_out = if m_air > 1e-9 { (self.w_in - m_dep / m_air).max(0.0) } else { self.w_in };
        if dt <= 0.0 {
            return;
        }
        let frosting = self.frost_on && self.t_fs < psychro::T_TRIPLE;
        if !self.defrosting {
            if frosting {
                self.mass += m_dep * dt / self.area;
                self.rho_f = frost_density(self.t_fs, self.rho_min, self.rho_max);
            } else {
                self.m_drained += m_dep * dt;
            }
            self.m_removed += m_dep * dt;
            self.heater = 0.0;
            self.t_since += dt;
            let frost_kg = self.mass * self.area;
            let start = match self.defrost {
                Defrost::Off => false,
                Defrost::Timed => self.t_since >= self.t_interval && frost_kg > 1e-4,
                Defrost::Demand => self.flow_ratio < self.flow_min && frost_kg > 1e-4,
            };
            if start {
                self.defrosting = true;
                self.t_def = 0.0;
            }
        } else {
            // the heater melts the frost: sensible heat of the ice up to 0 °C and the latent heat of fusion
            self.heater = self.p_heater;
            self.e_heater += self.p_heater * dt;
            let e_kg = psychro::H_IF + psychro::CP_ICE * (psychro::T_ZERO - self.t_fs).max(0.0);
            let melt = (self.eta_heater * self.p_heater * dt / e_kg).min(self.mass * self.area);
            self.mass = (self.mass - melt / self.area).max(0.0);
            self.m_drained += melt;
            self.t_def += dt;
            if self.mass <= 1e-9 || self.t_def >= self.t_max {
                self.defrosting = false;
                self.t_since = 0.0;
                self.t_def = 0.0;
                self.heater = 0.0;
            }
        }
        self.geometry();
    }

    /// Result channels: (name, unit).
    pub fn labels() -> &'static [(&'static str, &'static str)] {
        &[
            ("frost mass", "kg"),
            ("frost thickness", "mm"),
            ("frost density", "kg/m³"),
            ("frost surface temperature", "K"),
            ("air flow ratio", "-"),
            ("UA ratio", "-"),
            ("latent heat", "W"),
            ("sensible heat", "W"),
            ("inlet humidity ratio", "kg/kg"),
            ("outlet humidity ratio", "kg/kg"),
            ("inlet relative humidity", "-"),
            ("inlet dew point", "K"),
            ("moisture removed", "kg"),
            ("condensate drained", "kg"),
            ("defrosting", "-"),
            ("defrost heater power", "W"),
            ("defrost heater energy", "J"),
        ]
    }

    /// Values of the channels of [`CoilRt::labels`].
    pub fn outputs(&self) -> [f64; 17] {
        [
            self.mass * self.area,
            self.thickness * 1e3,
            self.rho_f,
            self.t_fs,
            self.flow_ratio,
            self.ua_ratio,
            self.q_lat,
            self.q_sens,
            self.w_in,
            self.w_out,
            self.rh_in,
            self.t_dew,
            self.m_removed,
            self.m_drained,
            f64::from(u8::from(self.defrosting)),
            self.heater,
            self.e_heater,
        ]
    }
}
