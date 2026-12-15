//! EN 14825 seasonal coefficient of performance (SCOP) climate-bin calculator and 4-way
//! reversing-valve cycle mode / reverse-cycle defrost penalty model.
//!
//! # Governing equations (SI units / kW & kWh for seasonal bins)
//!
//! ## 1. Seasonal Bin Method (EN 14825 / Commission Regulation (EU) No 813/2013)
//! Over outdoor temperature bins $(T_j, h_j)$ with balance point $T_{\text{bal}} = 16\ ^\circ\text{C}$
//! and design heating temperature $T_{\text{design,h}}$:
//! $$P_h(T_j) = P_{\text{design,h}} \frac{T_j - T_{\text{bal}}}{T_{\text{design,h}} - T_{\text{bal}}}, \qquad T_j < T_{\text{bal}}.$$
//! At each bin, the heat pump full-load heating capacity $P_{\text{cap}}(T_j)$ and full-load
//! $\text{COP}_{\text{full}}(T_j)$ are linearly interpolated from rating points. Below the
//! operating limit $T_{\text{ol}}$, compressor output is zero and the backup heater supplies the
//! entire load. Otherwise the heat pump delivers $P_{\text{hp}} = \min(P_h, P_{\text{cap}})$ at
//! part-load ratio $CR = P_{\text{hp}} / P_{\text{cap}} \in (0, 1]$, degraded by cyclic
//! degradation coefficient $C_d \in [0, 1]$ (using the air-to-air / AHRI 210/240 linear cyclic
//! degradation law $1 - C_d(1 - CR)$, consistent with [`crate::attest::checks::scop_on`]) and any
//! frosting/defrost factor $f_{\text{def}}(T_j) \in (0, 1]$:
//! $$\text{COP}_{\text{pl}}(T_j) = f_{\text{def}}(T_j)\,\text{COP}_{\text{full}}(T_j)\,\bigl(1 - C_d (1 - CR)\bigr),$$
//! while the electric backup heater (efficiency $\text{COP}_{\text{el}} = 1$) supplies
//! $P_{\text{el}}(T_j) = (P_h(T_j) - P_{\text{hp}}(T_j))^+$. The bivalent temperature $T_{\text{biv}}$
//! is the outdoor temperature where $P_{\text{cap}}(T_{\text{biv}}) = P_h(T_{\text{biv}})$.
//!
//! Seasonal active-mode and total SCOP:
//! $$Q_H = \sum_j h_j P_h(T_j), \qquad
//!   Q_{HE,\text{on}} = \sum_j h_j \left(\frac{P_{\text{hp}}(T_j)}{\text{COP}_{\text{pl}}(T_j)} + \frac{P_{\text{el}}(T_j)}{\text{COP}_{\text{el}}}\right),$$
//! $$\text{SCOP}_{\text{on}} = \frac{Q_H}{Q_{HE,\text{on}}}, \qquad
//!   \text{SCOP} = \frac{Q_H}{Q_{HE,\text{on}} + E_{\text{off}} + E_{\text{sb}} + E_{\text{to}} + E_{\text{ck}}}.$$
//!
//! ## 2. 4-Way Reversing-Valve Cycle Mode & Reverse-Cycle Defrost
//! A 4-way reversing valve switches the heat pump between **Heating** (outdoor coil = evaporator,
//! indoor coil = condenser), **Cooling**, and **Reverse-Cycle Defrost** (hot discharge gas routed
//! to the frosted outdoor coil while extracting heat from the indoor hydronic buffer).
//!
//! For accumulated frost mass $m_f$ [kg] at surface temperature $T_{fs} \le 0\ ^\circ\text{C}$ on
//! a coil of metal heat capacity $C_{\text{coil}}$ [J/K], the defrost thermal demand is:
//! $$E_{\text{melt}} = m_f \bigl[h_{if} + c_{\text{ice}}(T_0 - T_{fs})\bigr] + C_{\text{coil}} \Delta T_{\text{coil}},$$
//! where $h_{if} = 333.55\text{ kJ/kg}$ and $c_{\text{ice}} = 2108\text{ J/(kg·K)}$ ([`crate::psychro`]).
//! With reverse-cycle defrost compressor power $P_{\text{def}}$, defrost $\text{COP}_{\text{def}}$,
//! effective melt transfer fraction $\eta_{\text{def}}$, and 4-way valve pressure-equalization
//! switching loss $E_{\text{switch}}$:
//! $$Q_{\text{def}} = \text{COP}_{\text{def}} P_{\text{def}}, \qquad
//!   t_{\text{def}} = \frac{E_{\text{melt}}}{\eta_{\text{def}} Q_{\text{def}}}, \qquad
//!   Q_{\text{indoor,ext}} = Q_{\text{def}} - P_{\text{def}},$$
//! $$Q_{\text{net}} = Q_{\text{heat}} t_{\text{heat}} - Q_{\text{indoor,ext}} t_{\text{def}} - E_{\text{switch}}, \qquad
//!   W_{\text{tot}} = P_{\text{heat}} t_{\text{heat}} + P_{\text{def}} t_{\text{def}}, \qquad
//!   \text{COP}_{\text{eff}} = \frac{Q_{\text{net}}}{W_{\text{tot}}}.$$

use crate::attest::checks::BINS_AVERAGE;
use crate::psychro;
use serde::{Deserialize, Serialize};

// -----------------------------------------------------------------------------------------------
// 1. 4-way reversing-valve cycle mode & reverse-cycle defrost penalty model
// -----------------------------------------------------------------------------------------------

/// Operating mode of a 4-way reversing-valve heat pump.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReversingValveMode {
    /// Normal space/water heating (outdoor = evaporator, indoor = condenser).
    Heating,
    /// Space cooling (outdoor = condenser, indoor = evaporator).
    Cooling,
    /// Reverse-cycle defrost (hot discharge gas melts outdoor frost, extracting heat from indoor loop).
    ReverseCycleDefrost,
}

impl ReversingValveMode {
    /// Sign of heat delivered to the indoor heat exchanger (+1 heating, -1 cooling/defrost).
    pub fn indoor_heat_sign(self) -> f64 {
        match self {
            ReversingValveMode::Heating => 1.0,
            ReversingValveMode::Cooling | ReversingValveMode::ReverseCycleDefrost => -1.0,
        }
    }

    /// Sign of heat absorbed at the outdoor coil (+1 evaporator in heating, -1 condenser in cooling/defrost).
    pub fn outdoor_heat_sign(self) -> f64 {
        -self.indoor_heat_sign()
    }
}

/// Parameters of one heating + reverse-cycle defrost cycle through a 4-way reversing valve.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReverseCycleDefrostSpec {
    /// Steady heating capacity during the heating interval [W].
    pub q_heat_w: f64,
    /// Steady heating COP during the heating interval [-].
    pub cop_heat: f64,
    /// Duration of heating interval between defrosts [s] (typically 2400–5400 s).
    pub t_heat_s: f64,
    /// Frost mass accumulated on the outdoor coil over `t_heat_s` [kg].
    pub frost_mass_kg: f64,
    /// Representative frost surface temperature $T_{fs}$ [K] (below 273.15 K).
    pub t_frost_k: f64,
    /// Outdoor coil metal heat capacity $C_{\text{coil}}$ [J/K].
    pub coil_heat_cap_j_per_k: f64,
    /// Coil metal temperature swing during defrost $\Delta T_{\text{coil}}$ [K] (e.g. -5 °C -> +10 °C = 15 K).
    pub coil_dt_k: f64,
    /// Compressor electrical power during reverse-cycle defrost [W].
    pub p_comp_defrost_w: f64,
    /// Reverse-cycle defrost thermal COP ($Q_{\text{outdoor}} / P_{\text{comp,def}}$) [-].
    pub cop_defrost: f64,
    /// Fraction of outdoor defrost heat actually melting frost + warming coil $\eta_{\text{def}} \in (0, 1]$
    /// (remainder lost by convection/drainage to outdoor air).
    pub eta_defrost: f64,
    /// 4-way reversing-valve switching & pressure-equalization thermal loss per cycle [J].
    pub e_switch_loss_j: f64,
}

impl ReverseCycleDefrostSpec {
    /// Representative 8 kW residential R-290 monobloc heat pump defrost cycle at 2 °C / 85% RH.
    pub fn residential_monobloc_2c() -> Self {
        Self {
            q_heat_w: 7500.0,
            cop_heat: 3.6,
            t_heat_s: 3600.0,
            frost_mass_kg: 0.75,
            t_frost_k: 268.15, // -5 °C
            coil_heat_cap_j_per_k: 12_000.0,
            coil_dt_k: 15.0,
            p_comp_defrost_w: 1600.0,
            cop_defrost: 3.2,
            eta_defrost: 0.65,
            e_switch_loss_j: 120_000.0,
        }
    }
}

/// Output metrics of one heating + reverse-cycle defrost cycle.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ReverseCycleDefrostResult {
    /// Total thermal energy required to melt frost and warm the coil [J].
    pub e_melt_j: f64,
    /// Reverse-cycle defrost duration [s].
    pub t_defrost_s: f64,
    /// Heat extracted from the indoor hydronic buffer during defrost [J].
    pub e_indoor_extracted_j: f64,
    /// Net useful heating delivered over the complete cycle [J].
    pub e_net_heat_j: f64,
    /// Total electrical energy consumed over heating + defrost [J].
    pub e_elec_total_j: f64,
    /// Cycle-averaged effective heating COP [-].
    pub cop_effective: f64,
    /// Defrost COP retention factor $\text{COP}_{\text{eff}} / \text{COP}_{\text{steady}} \in (0, 1]$.
    pub cop_factor: f64,
    /// Relative COP penalty $1 - f_{\text{def}}$ [-].
    pub cop_penalty_frac: f64,
}

/// Evaluates the energy balance, duration, indoor extraction and COP penalty of a 4-way
/// reversing-valve reverse-cycle defrost cycle.
pub fn evaluate_reverse_cycle_defrost(s: &ReverseCycleDefrostSpec) -> ReverseCycleDefrostResult {
    let dt_ice = (psychro::T_ZERO - s.t_frost_k).max(0.0);
    let e_melt_j = s.frost_mass_kg.max(0.0) * (psychro::H_IF + psychro::CP_ICE * dt_ice)
        + s.coil_heat_cap_j_per_k.max(0.0) * s.coil_dt_k.max(0.0);

    let q_def_w = (s.cop_defrost.max(1.0) * s.p_comp_defrost_w).max(1.0);
    let t_defrost_s = if e_melt_j > 0.0 {
        e_melt_j / (s.eta_defrost.clamp(0.05, 1.0) * q_def_w)
    } else {
        0.0
    };
    let q_indoor_ext_w = (q_def_w - s.p_comp_defrost_w).max(0.0);
    let e_indoor_extracted_j = q_indoor_ext_w * t_defrost_s;

    let e_heat_gross = s.q_heat_w.max(0.0) * s.t_heat_s.max(0.0);
    let e_net_heat_j = (e_heat_gross - e_indoor_extracted_j - s.e_switch_loss_j.max(0.0)).max(0.0);

    let p_heat_el = s.q_heat_w.max(0.0) / s.cop_heat.max(1e-6);
    let e_elec_total_j = p_heat_el * s.t_heat_s.max(0.0) + s.p_comp_defrost_w.max(0.0) * t_defrost_s;

    let cop_effective = if e_elec_total_j > 0.0 { e_net_heat_j / e_elec_total_j } else { 0.0 };
    let cop_factor = if s.cop_heat > 0.0 { (cop_effective / s.cop_heat).clamp(0.0, 1.0) } else { 0.0 };

    ReverseCycleDefrostResult {
        e_melt_j,
        t_defrost_s,
        e_indoor_extracted_j,
        e_net_heat_j,
        e_elec_total_j,
        cop_effective,
        cop_factor,
        cop_penalty_frac: (1.0 - cop_factor).max(0.0),
    }
}

// -----------------------------------------------------------------------------------------------
// 2. EN 14825 seasonal climate-bin SCOP calculator
// -----------------------------------------------------------------------------------------------

/// Climate zone for seasonal bin heating performance evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClimateZone {
    /// European Average climate ($T_{\text{design,h}} = -10\ ^\circ\text{C}$, 4910 h;
    /// Commission Regulation (EU) No 813/2013, Annex III, Table 5 public legal text).
    Average,
    /// Open parametric Warmer-climate bin distribution ($T_{\text{design,h}} = +2\ ^\circ\text{C}$, 3590 h).
    Warmer,
    /// Open parametric Colder-climate bin distribution ($T_{\text{design,h}} = -22\ ^\circ\text{C}$, 6446 h).
    Colder,
    /// User-supplied custom climate bins `(t_out_c, hours)` and design outdoor temperature [°C].
    Custom {
        t_design_h_c: f64,
        bins: Vec<(f64, f64)>,
    },
}

impl ClimateZone {
    /// Design outdoor heating temperature $T_{\text{design,h}}$ [°C].
    pub fn t_design_h_c(&self) -> f64 {
        match self {
            ClimateZone::Average => -10.0,
            ClimateZone::Warmer => 2.0,
            ClimateZone::Colder => -22.0,
            ClimateZone::Custom { t_design_h_c, .. } => *t_design_h_c,
        }
    }

    /// Seasonal outdoor-temperature bins `(Tj [°C], hours [h])`.
    pub fn bins(&self) -> Vec<(f64, f64)> {
        match self {
            ClimateZone::Average => BINS_AVERAGE.to_vec(),
            ClimateZone::Warmer => parametric_bins(2, 15, 10.5, 4.2, 3590.0),
            ClimateZone::Colder => parametric_bins(-22, 15, 0.5, 7.5, 6446.0),
            ClimateZone::Custom { bins, .. } => bins.clone(),
        }
    }
}

/// Smooth open-form Gaussian bin distribution on integer temperatures `[t_lo, t_hi]` normalized
/// to exact total season hours `total_hours`.
fn parametric_bins(t_lo: i32, t_hi: i32, mean_c: f64, sigma_c: f64, total_hours: f64) -> Vec<(f64, f64)> {
    let mut raw: Vec<(f64, f64)> = (t_lo..=t_hi)
        .map(|ti| {
            let t = ti as f64;
            let z = (t - mean_c) / sigma_c.max(0.5);
            (t, (-0.5 * z * z).exp())
        })
        .collect();
    let sum: f64 = raw.iter().map(|x| x.1).sum::<f64>().max(1e-12);
    for r in &mut raw {
        r.1 = r.1 * total_hours / sum;
    }
    raw
}

/// Full-load heat pump rating point at one outdoor air temperature.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatPumpRatingPoint {
    /// Outdoor dry-bulb temperature $T_j$ [°C].
    pub t_out_c: f64,
    /// Full-load heating capacity $P_{\text{cap}}(T_j)$ [kW].
    pub capacity_kw: f64,
    /// Full-load steady-state heating COP $\text{COP}_{\text{full}}(T_j)$ [-].
    pub cop: f64,
}

/// Standby and auxiliary mode electrical loads for full EN 14825 SCOP.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct StandbyModes {
    /// Off-mode power [W] and annual hours [h].
    pub p_off_w: f64,
    pub h_off: f64,
    /// Standby-mode power [W] and annual hours [h].
    pub p_sb_w: f64,
    pub h_sb: f64,
    /// Thermostat-off mode power [W] and annual hours [h].
    pub p_to_w: f64,
    pub h_to: f64,
    /// Crankcase heater power [W] and annual hours [h].
    pub p_ck_w: f64,
    pub h_ck: f64,
}

impl StandbyModes {
    /// Total seasonal auxiliary electrical energy [kWh].
    pub fn energy_kwh(&self) -> f64 {
        (self.p_off_w * self.h_off
            + self.p_sb_w * self.h_sb
            + self.p_to_w * self.h_to
            + self.p_ck_w * self.h_ck)
            / 1000.0
    }
}

/// Frosting / reverse-cycle defrost penalty envelope applied across low-temperature humid bins.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BinDefrostPenalty {
    /// Lower outdoor temperature of the active frosting band [°C] (default -7 °C).
    pub t_frost_min_c: f64,
    /// Upper outdoor temperature of the active frosting band [°C] (default +6 °C).
    pub t_frost_max_c: f64,
    /// Peak COP retention factor $f_{\text{def}} \in (0, 1]$ at the worst frosting point (~+1 to +2 °C).
    pub min_cop_factor: f64,
}

impl BinDefrostPenalty {
    /// Derives a seasonal bin defrost envelope from a [`ReverseCycleDefrostResult`].
    pub fn from_cycle(res: &ReverseCycleDefrostResult) -> Self {
        Self {
            t_frost_min_c: -7.0,
            t_frost_max_c: 6.0,
            min_cop_factor: res.cop_factor.clamp(0.5, 1.0),
        }
    }

    /// Smooth triangular/raised-cosine defrost COP factor $f_{\text{def}}(T_j) \in [\text{min}, 1]$
    /// peaking in severity at the midpoint of the frosting band (~0 to +2 °C).
    pub fn factor_at(&self, t_out_c: f64) -> f64 {
        if t_out_c <= self.t_frost_min_c || t_out_c >= self.t_frost_max_c {
            return 1.0;
        }
        let u = (t_out_c - self.t_frost_min_c) / (self.t_frost_max_c - self.t_frost_min_c).max(0.1);
        let weight = (std::f64::consts::PI * u).sin().max(0.0);
        1.0 - weight * (1.0 - self.min_cop_factor.clamp(0.0, 1.0))
    }
}

/// Full input specification for an EN 14825 seasonal SCOP evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScopSpec {
    pub climate: ClimateZone,
    /// Design heating load $P_{\text{design,h}}$ at $T_{\text{design,h}}$ [kW].
    pub p_design_h_kw: f64,
    /// Building zero-load balance temperature $T_{\text{bal}}$ [°C] (EN 14825 default: 16 °C).
    pub t_balance_c: f64,
    /// Operating limit temperature $T_{\text{ol}}$ [°C] below which compressor shuts off (default -15 °C).
    pub t_ol_c: f64,
    /// Part-load degradation coefficient $C_d \in [0, 1]$ (0 = ideal, 0.25 = default inverter/air-water).
    pub c_d: f64,
    /// Electric backup heater COP (default 1.0).
    pub backup_cop: f64,
    /// Optional reverse-cycle defrost penalty envelope across frosting bins.
    pub defrost: Option<BinDefrostPenalty>,
    /// Standby / crankcase / thermostat-off auxiliary energy terms.
    pub standby: StandbyModes,
}

impl Default for ScopSpec {
    fn default() -> Self {
        Self {
            climate: ClimateZone::Average,
            p_design_h_kw: 8.0,
            t_balance_c: 16.0,
            t_ol_c: -15.0,
            c_d: 0.25,
            backup_cop: 1.0,
            defrost: None,
            standby: StandbyModes::default(),
        }
    }
}

/// Per-bin detailed breakdown from [`compute_scop`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScopBinRow {
    pub t_out_c: f64,
    pub hours: f64,
    pub load_kw: f64,
    pub capacity_kw: f64,
    pub delivered_hp_kw: f64,
    pub backup_kw: f64,
    pub part_load_ratio: f64,
    pub cop_effective: f64,
    pub elec_kw: f64,
}

/// Complete EN 14825 SCOP calculation result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScopSummary {
    /// Active-mode seasonal coefficient of performance $\text{SCOP}_{\text{on}}$ [-].
    pub scop_on: f64,
    /// Full seasonal coefficient of performance including standby/off/crankcase modes [-].
    pub scop: f64,
    /// Total seasonal heating energy delivered $Q_H$ [kWh].
    pub q_heat_kwh: f64,
    /// Active-mode electrical input (heat pump + backup) $Q_{HE,\text{on}}$ [kWh].
    pub q_elec_on_kwh: f64,
    /// Total auxiliary / standby electrical energy [kWh].
    pub q_elec_aux_kwh: f64,
    /// Seasonal backup electric heater thermal energy [kWh].
    pub backup_heat_kwh: f64,
    /// Share of seasonal heating supplied by the backup heater [-].
    pub backup_heat_share: f64,
    /// Computed bivalent temperature $T_{\text{biv}}$ where capacity meets building load [°C].
    pub t_bivalent_c: f64,
    /// Total hours in the climate season [h].
    pub total_hours: f64,
    /// Per-bin results.
    pub bins: Vec<ScopBinRow>,
}

fn interp_clamped(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let k = xs.partition_point(|v| *v <= x);
    let (x0, x1, y0, y1) = (xs[k - 1], xs[k], ys[k - 1], ys[k]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0).max(1e-12)
}

/// Computes EN 14825 seasonal SCOP, bivalent temperature, backup heater integration, and per-bin
/// telemetry from full-load heat pump rating points.
pub fn compute_scop(spec: &ScopSpec, rating_points: &[HeatPumpRatingPoint]) -> Result<ScopSummary, String> {
    if rating_points.is_empty() {
        return Err("at least one heat pump rating point is required".into());
    }
    if spec.p_design_h_kw <= 0.0 {
        return Err("p_design_h_kw must be positive".into());
    }
    let mut pts = rating_points.to_vec();
    pts.sort_by(|a, b| a.t_out_c.total_cmp(&b.t_out_c));
    let xs: Vec<f64> = pts.iter().map(|p| p.t_out_c).collect();
    let caps: Vec<f64> = pts.iter().map(|p| p.capacity_kw.max(0.0)).collect();
    let cops: Vec<f64> = pts.iter().map(|p| p.cop.max(1e-6)).collect();

    let t_design = spec.climate.t_design_h_c();
    let t_bal = spec.t_balance_c;
    if t_design >= t_bal {
        return Err(format!("design outdoor temperature ({t_design} °C) must be below balance temperature ({t_bal} °C)"));
    }

    let load_at = |tj: f64| -> f64 {
        (spec.p_design_h_kw * (tj - t_bal) / (t_design - t_bal)).max(0.0)
    };

    // Locate bivalent temperature T_biv in [t_design, t_bal] where cap(T) == load(T)
    let t_bivalent_c = {
        let f_diff = |t: f64| interp_clamped(&xs, &caps, t) - load_at(t);
        if f_diff(t_design) >= 0.0 {
            t_design
        } else if f_diff(t_bal) <= 0.0 {
            t_bal
        } else {
            let (mut lo, mut hi) = (t_design, t_bal);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if f_diff(mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
    };

    let bins = spec.climate.bins();
    let mut q_heat_kwh = 0.0;
    let mut q_elec_on_kwh = 0.0;
    let mut backup_heat_kwh = 0.0;
    let mut total_hours = 0.0;
    let mut rows = Vec::with_capacity(bins.len());

    let cd = spec.c_d.clamp(0.0, 0.99);
    let cop_el = spec.backup_cop.max(0.1);

    for (tj, h) in bins {
        let load = load_at(tj);
        let cap_raw = interp_clamped(&xs, &caps, tj);
        let cap = if tj < spec.t_ol_c { 0.0 } else { cap_raw };
        let cop_full = interp_clamped(&xs, &cops, tj);
        let f_def = spec.defrost.map(|d| d.factor_at(tj)).unwrap_or(1.0);

        let delivered = load.min(cap);
        let backup = (load - delivered).max(0.0);
        let cr = if cap > 1e-9 { (delivered / cap).clamp(0.0, 1.0) } else { 0.0 };
        let cop_eff = (f_def * cop_full * (1.0 - cd * (1.0 - cr))).max(1e-6);
        let elec = (if delivered > 0.0 { delivered / cop_eff } else { 0.0 }) + backup / cop_el;

        q_heat_kwh += h * load;
        q_elec_on_kwh += h * elec;
        backup_heat_kwh += h * backup;
        total_hours += h;

        rows.push(ScopBinRow {
            t_out_c: tj,
            hours: h,
            load_kw: load,
            capacity_kw: cap,
            delivered_hp_kw: delivered,
            backup_kw: backup,
            part_load_ratio: cr,
            cop_effective: cop_eff,
            elec_kw: elec,
        });
    }

    let q_elec_aux_kwh = spec.standby.energy_kwh();
    let scop_on = if q_elec_on_kwh > 0.0 { q_heat_kwh / q_elec_on_kwh } else { 0.0 };
    let scop = if q_elec_on_kwh + q_elec_aux_kwh > 0.0 {
        q_heat_kwh / (q_elec_on_kwh + q_elec_aux_kwh)
    } else {
        0.0
    };
    let backup_heat_share = if q_heat_kwh > 0.0 { backup_heat_kwh / q_heat_kwh } else { 0.0 };

    Ok(ScopSummary {
        scop_on,
        scop,
        q_heat_kwh,
        q_elec_on_kwh,
        q_elec_aux_kwh,
        backup_heat_kwh,
        backup_heat_share,
        t_bivalent_c,
        total_hours,
        bins: rows,
    })
}
