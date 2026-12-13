//! AI data-center liquid cooling pod analysis: GPU/AI training workload trace generator and
//! CSV parser, ASHRAE W-class facility-water boundaries, multi-rack CDU redundant N+1 pump
//! failover transients, cold-plate hydraulic/thermal manifold balance, dry-cooler and
//! waste-heat-reuse heat-pump branch KPIs (PUE, ERE, junction margin, exergy).
//!
//! # Governing equations (SI units)
//!
//! ## 1. Parallel Rack Manifold Hydraulic Balance
//! Each rack cold-plate branch $i = 1 \dots N$ obeys a quadratic-plus-laminar pressure-drop law
//! $$\Delta p_i(Q_i) = k_{\text{lin},i} Q_i + k_{\text{quad},i} Q_i^2, \qquad Q_i \ge 0,$$
//! whose monotone inverse gives branch flow $Q_i(\Delta p_{\text{br}})$. With $M$ parallel active
//! CDU pumps of speed ratios $s_k = N_k / N_{\text{rated}}$ and shut-off check valves:
//! $$\Delta p_{\text{pump},k}(q_k) = \rho g H_0 s_k^2 \left[1 - \left(\frac{q_k}{Q_{\max} s_k}\right)^2\right],$$
//! total flow is $Q_{\text{tot}} = \sum_k q_k(\Delta p_{\text{pump}}) = \sum_i Q_i(\Delta p_{\text{br}})$
//! with common header/HX drop $\Delta p_{\text{pump}} = \Delta p_{\text{br}} + k_{\text{common}} Q_{\text{tot}}^2$.
//!
//! ## 2. Energy Balance, Chip Junction Margin & Heat Reuse
//! For rack $i$ with IT power $P_{\text{IT},i}$ and liquid capture fraction $\alpha_{\text{liq},i}$:
//! $$Q_{\text{liq},i} = \alpha_{\text{liq},i} P_{\text{IT},i}, \qquad
//!   Q_{\text{air},i} = (1 - \alpha_{\text{liq},i}) P_{\text{IT},i},$$
//! $$UA_i(Q_i) = UA_{\text{rated},i} \left(\frac{Q_i}{Q_{\text{rated},i}}\right)^{n_i}, \qquad
//!   T_{\text{out},i} = T_{\text{sup}} + \frac{Q_{\text{liq},i}}{\rho c_p Q_i},$$
//! $$T_{\text{cp},i} = \frac{T_{\text{sup}} + T_{\text{out},i}}{2} + \frac{Q_{\text{liq},i}}{UA_i(Q_i)}, \qquad
//!   T_{j,i} = T_{\text{cp},i} + \frac{Q_{\text{liq},i}}{N_{\text{gpu},i}} (R_{jc} + R_{\text{tim}}).$$
//! Total liquid loop rejection closes identically:
//! $$Q_{\text{rej}} = \rho c_p Q_{\text{tot}} (T_{\text{ret}} - T_{\text{sup}}) = \sum_{i=1}^{N} Q_{\text{liq},i} + P_{\text{pump,heat}}.$$
//! A fraction $f_{\text{reuse}} \in [0, 1]$ feeds the evaporator of a waste-heat-reuse heat pump
//! lifting heat to district-heating temperature $T_{\text{dh}}$ at $\text{COP}_{\text{hp}} = \eta_{\text{II}} T_{\text{dh}} / (T_{\text{dh}} - T_{\text{evap}})$:
//! $$Q_{\text{dh}} = Q_{\text{evap}} \frac{\text{COP}_{\text{hp}}}{\text{COP}_{\text{hp}} - 1}, \qquad
//!   P_{\text{hp}} = Q_{\text{dh}} - Q_{\text{evap}}, \qquad
//!   \dot{E}_{x,\text{dh}} = Q_{\text{dh}} \left(1 - \frac{T_0}{T_{\text{dh}}}\right).$$
//! Facility efficiency metrics:
//! $$\text{PUE} = \frac{P_{\text{IT}} + P_{\text{pump,el}} + P_{\text{dry\_cooler}} + P_{\text{air\_cooling}}}{P_{\text{IT}}}, \qquad
//!   \text{ERE} = \frac{P_{\text{IT}} + P_{\text{cooling}} + P_{\text{hp}} - Q_{\text{dh}}}{P_{\text{IT}}}.$$

use crate::model::FnSpec;
use serde::{Deserialize, Serialize};

/// Gravitational acceleration [m/s²].
const G_ACCEL: f64 = 9.80665;

// -----------------------------------------------------------------------------------------------
// 1. GPU / AI training workload trace generator & CSV parser
// -----------------------------------------------------------------------------------------------

/// Single timestamped IT power sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadPoint {
    pub time_s: f64,
    pub power_w: f64,
}

/// Generates a synthetic AI training workload power profile for a GPU cluster or rack:
/// repeated forward/backward compute steps at `p_peak_w` separated by short AllReduce
/// collective-communication dips (`allreduce_dip_frac` of peak) and periodic checkpointing pauses.
///
/// * `n_gpus`: number of accelerators in the rack/node.
/// * `p_idle_w`: per-GPU idle power [W] (e.g. 120 W).
/// * `p_peak_w`: per-GPU peak training power [W] (e.g. 700–1200 W).
/// * `step_period_s`: training iteration period [s] (e.g. 20–60 s for macro-batch averaging).
/// * `allreduce_dip_frac`: fractional power level during collective sync (e.g. 0.55).
/// * `t_end_s`: trace duration [s].
/// * `dt_s`: output sampling interval [s].
pub fn generate_ai_training_trace(
    n_gpus: usize,
    p_idle_w: f64,
    p_peak_w: f64,
    step_period_s: f64,
    allreduce_dip_frac: f64,
    t_end_s: f64,
    dt_s: f64,
) -> Vec<WorkloadPoint> {
    let ng = n_gpus.max(1) as f64;
    let period = step_period_s.max(1.0);
    let dip = allreduce_dip_frac.clamp(0.1, 1.0);
    let dt = dt_s.max(0.1);
    let n_pts = ((t_end_s / dt).ceil() as usize).max(1);
    let mut out = Vec::with_capacity(n_pts + 1);

    for k in 0..=n_pts {
        let t = (k as f64 * dt).min(t_end_s);
        let phase = (t % period) / period;
        let cycle_idx = (t / period).floor() as usize;
        // Every 10th step includes a brief storage checkpoint dip near idle
        let frac = if cycle_idx > 0 && cycle_idx % 10 == 0 && phase > 0.80 {
            0.25
        } else if phase < 0.08 {
            // ramp into compute kernel
            dip + (1.0 - dip) * (phase / 0.08)
        } else if phase < 0.82 {
            // sustained GEMM / attention compute plateau with minor micro-variation
            0.96 + 0.04 * (std::f64::consts::TAU * (phase - 0.08) / 0.74).sin()
        } else {
            // AllReduce gradient sync dip
            dip
        };
        let p_gpu = p_idle_w + (p_peak_w - p_idle_w).max(0.0) * frac.clamp(0.0, 1.0);
        out.push(WorkloadPoint { time_s: t, power_w: ng * p_gpu });
    }
    out
}

/// Converts a workload trace into an OMP [`FnSpec::Table`] suitable for `th_delphi` `p_diss`
/// or `th_heat_source` `P`.
pub fn workload_to_fnspec(trace: &[WorkloadPoint]) -> FnSpec {
    if trace.is_empty() {
        return FnSpec::Const { v: 0.0 };
    }
    FnSpec::Table {
        pts: trace.iter().map(|p| [p.time_s, p.power_w]).collect(),
    }
}

/// Parses a two-column workload CSV (`time_s,power_w`) with optional header line and `#` comments.
/// Accepts comma, semicolon, or whitespace separators and validates monotonic non-negative times.
pub fn parse_workload_csv(csv: &str) -> Result<Vec<WorkloadPoint>, String> {
    let mut pts = Vec::new();
    for (line_no, raw) in csv.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() < 2 {
            return Err(format!("line {}: expected at least 2 columns (time_s, power_w)", line_no + 1));
        }
        let t_parse = cols[0].parse::<f64>();
        let p_parse = cols[1].parse::<f64>();
        match (t_parse, p_parse) {
            (Ok(t), Ok(p)) => {
                if !t.is_finite() || !p.is_finite() {
                    return Err(format!("line {}: non-finite value", line_no + 1));
                }
                if t < 0.0 || p < 0.0 {
                    return Err(format!("line {}: time and power must be non-negative", line_no + 1));
                }
                if let Some(prev) = pts.last().map(|x: &WorkloadPoint| x.time_s)
                    && t < prev
                {
                    return Err(format!("line {}: timestamps must be non-decreasing ({t} < {prev})", line_no + 1));
                }
                pts.push(WorkloadPoint { time_s: t, power_w: p });
            }
            _ => {
                // Allow a single non-numeric header row before data
                if pts.is_empty() {
                    continue;
                }
                return Err(format!("line {}: invalid numeric entry '{}'", line_no + 1, line));
            }
        }
    }
    if pts.is_empty() {
        return Err("workload CSV contains no data points".into());
    }
    Ok(pts)
}

/// Time-weighted mean power [W] of a piecewise-linear workload trace.
pub fn workload_mean_power_w(trace: &[WorkloadPoint]) -> f64 {
    if trace.is_empty() {
        return 0.0;
    }
    if trace.len() == 1 {
        return trace[0].power_w;
    }
    let mut e = 0.0;
    let mut dt_tot = 0.0;
    for w in trace.windows(2) {
        let dt = (w[1].time_s - w[0].time_s).max(0.0);
        e += 0.5 * (w[0].power_w + w[1].power_w) * dt;
        dt_tot += dt;
    }
    if dt_tot > 0.0 { e / dt_tot } else { trace[0].power_w }
}

// -----------------------------------------------------------------------------------------------
// 2. ASHRAE W-class facility-water boundary specs
// -----------------------------------------------------------------------------------------------

/// ASHRAE TC 9.9 liquid-cooling facility-water classes (W1–W5 / W+).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AshraeWClass {
    /// W1 (W17): chilled water supply 2–17 °C (chiller required year-round).
    W1,
    /// W2 (W27): facility water supply 2–27 °C (chiller + waterside economizer).
    W2,
    /// W3 (W32): facility water supply 2–32 °C (cooling tower / fluid cooler economization).
    W3,
    /// W4 (W45): warm facility water supply 2–45 °C (chiller-less dry cooler in most climates).
    W4,
    /// W5: hot facility water supply > 45 °C (up to ~55 °C; direct heat reuse ready).
    W5,
    /// W+: high-temperature direct-to-chip warm-water loop (50–60 °C supply, direct district heating).
    WPlus,
}

/// Facility-water thermal boundary specification derived from an [`AshraeWClass`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FacilityWaterBoundary {
    pub class: AshraeWClass,
    pub label: &'static str,
    /// Minimum allowed facility supply temperature [°C].
    pub t_supply_min_c: f64,
    /// Maximum allowed facility supply temperature [°C].
    pub t_supply_max_c: f64,
    /// Nominal design supply temperature [K].
    pub t_supply_design_k: f64,
    /// Typical dry-cooler / heat-rejection approach temperature [K].
    pub dry_cooler_approach_k: f64,
    /// Whether chiller-less dry-cooler free cooling is feasible at 30 °C outdoor air.
    pub chillerless_at_30c_air: bool,
    /// Whether return water temperature is high enough for direct or high-COP heat reuse.
    pub heat_reuse_ready: bool,
}

impl AshraeWClass {
    /// Open engineering facility-water boundary specification for this W-class.
    pub fn boundary(self) -> FacilityWaterBoundary {
        match self {
            AshraeWClass::W1 => FacilityWaterBoundary {
                class: self,
                label: "W1 (<= 17 °C chilled water)",
                t_supply_min_c: 2.0,
                t_supply_max_c: 17.0,
                t_supply_design_k: 273.15 + 15.0,
                dry_cooler_approach_k: 5.0,
                chillerless_at_30c_air: false,
                heat_reuse_ready: false,
            },
            AshraeWClass::W2 => FacilityWaterBoundary {
                class: self,
                label: "W2 (<= 27 °C economized)",
                t_supply_min_c: 2.0,
                t_supply_max_c: 27.0,
                t_supply_design_k: 273.15 + 25.0,
                dry_cooler_approach_k: 5.0,
                chillerless_at_30c_air: false,
                heat_reuse_ready: false,
            },
            AshraeWClass::W3 => FacilityWaterBoundary {
                class: self,
                label: "W3 (<= 32 °C tower/fluid cooler)",
                t_supply_min_c: 2.0,
                t_supply_max_c: 32.0,
                t_supply_design_k: 273.15 + 30.0,
                dry_cooler_approach_k: 5.0,
                chillerless_at_30c_air: false,
                heat_reuse_ready: true,
            },
            AshraeWClass::W4 => FacilityWaterBoundary {
                class: self,
                label: "W4 (<= 45 °C chiller-less warm water)",
                t_supply_min_c: 2.0,
                t_supply_max_c: 45.0,
                t_supply_design_k: 273.15 + 40.0,
                dry_cooler_approach_k: 6.0,
                chillerless_at_30c_air: true,
                heat_reuse_ready: true,
            },
            AshraeWClass::W5 => FacilityWaterBoundary {
                class: self,
                label: "W5 (> 45 °C heat-reuse warm water)",
                t_supply_min_c: 2.0,
                t_supply_max_c: 55.0,
                t_supply_design_k: 273.15 + 48.0,
                dry_cooler_approach_k: 6.0,
                chillerless_at_30c_air: true,
                heat_reuse_ready: true,
            },
            AshraeWClass::WPlus => FacilityWaterBoundary {
                class: self,
                label: "W+ (50–60 °C direct heat reuse)",
                t_supply_min_c: 45.0,
                t_supply_max_c: 60.0,
                t_supply_design_k: 273.15 + 52.0,
                dry_cooler_approach_k: 6.0,
                chillerless_at_30c_air: true,
                heat_reuse_ready: true,
            },
        }
    }

    /// Checks whether a candidate supply temperature `t_supply_c` [°C] lies within the class envelope.
    pub fn contains_temp_c(self, t_supply_c: f64) -> bool {
        let b = self.boundary();
        t_supply_c >= b.t_supply_min_c && t_supply_c <= b.t_supply_max_c
    }
}

// -----------------------------------------------------------------------------------------------
// 3. Multi-rack AI liquid cooling pod hydraulic/thermal solver & N+1 CDU pump failover
// -----------------------------------------------------------------------------------------------

/// Centrifugal CDU pump curve specification (quadratic head-flow with affinity laws).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CduPumpSpec {
    /// Shut-off head $H_0$ at rated speed [m].
    pub h0_m: f64,
    /// Free-delivery flow $Q_{\max}$ at rated speed [L/min].
    pub q_max_lpm: f64,
    /// Best-efficiency flow $Q_{\text{bep}}$ [L/min].
    pub q_bep_lpm: f64,
    /// Peak hydraulic efficiency $\eta_{\text{peak}} \in (0, 1)$.
    pub eta_peak: f64,
    /// Motor + VFD electrical efficiency $\eta_{\text{motor}} \in (0, 1)$.
    pub eta_motor: f64,
    /// Fraction of hydraulic loss (shaft - hydraulic power) heating the coolant.
    pub heat_frac: f64,
}

impl CduPumpSpec {
    /// Typical 600 kW-class CDU centrifugal pump (18 m shut-off head, 420 L/min free delivery).
    pub fn cdu_600kw_default() -> Self {
        Self {
            h0_m: 18.0,
            q_max_lpm: 420.0,
            q_bep_lpm: 220.0,
            eta_peak: 0.72,
            eta_motor: 0.92,
            heat_frac: 1.0,
        }
    }

    /// Flow rate $q$ [m³/s] delivered by one pump at speed ratio `speed_frac` against differential
    /// pressure `dp_pa` [Pa] (0 if `dp_pa >= shutoff`, blocked by check valve).
    pub fn flow_m3s_at_dp(&self, speed_frac: f64, dp_pa: f64, rho: f64) -> f64 {
        let s = speed_frac.max(0.0);
        if s < 1e-6 {
            return 0.0;
        }
        let dp_shutoff = rho * G_ACCEL * self.h0_m * s * s;
        if dp_pa >= dp_shutoff || dp_shutoff <= 0.0 {
            return 0.0;
        }
        let q_max_m3s = (self.q_max_lpm / 60_000.0) * s;
        q_max_m3s * (1.0 - (dp_pa.max(0.0) / dp_shutoff)).sqrt()
    }

    /// Hydraulic efficiency at `(q_m3s, speed_frac)` (parabolic around $Q_{\text{bep}}$ with floor 0.15).
    pub fn hydraulic_eta(&self, q_m3s: f64, speed_frac: f64) -> f64 {
        let s = speed_frac.max(1e-6);
        let q_bep_m3s = (self.q_bep_lpm / 60_000.0) * s;
        let x = (q_m3s / q_bep_m3s.max(1e-9)).clamp(0.0, 2.0);
        (self.eta_peak * (2.0 * x - x * x)).max(0.15)
    }
}

/// Hydraulic and thermal specification of one liquid-cooled AI server rack branch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColdPlateBranchSpec {
    pub name: String,
    /// Total rack IT electrical power $P_{\text{IT}}$ [W] (e.g. 120 kW).
    pub p_it_w: f64,
    /// Fraction of IT heat captured by direct-to-chip liquid cold plates $\alpha_{\text{liq}} \in [0, 1]$.
    pub alpha_liq: f64,
    /// Number of high-power GPUs sharing the rack cold-plate loop.
    pub n_gpus: usize,
    /// Rated volumetric flow rate of the rack manifold [L/min].
    pub q_rated_lpm: f64,
    /// Rack manifold + cold-plate pressure drop at rated flow [Pa].
    pub dp_rated_pa: f64,
    /// Quadratic fraction of pressure drop $\lambda_{\text{quad}} \in [0, 1]$ (rest is linear laminar).
    pub quad_share: f64,
    /// Rated cold-plate liquid-to-wall thermal conductance $UA_{\text{rated}}$ [W/K].
    pub ua_rated_w_per_k: f64,
    /// Nusselt / flow conductance exponent $n$ in $UA \propto Q^n$ (0.8 turbulent).
    pub flow_exp: f64,
    /// Per-GPU junction-to-case + TIM thermal resistance $R_{jc} + R_{\text{tim}}$ [K/W].
    pub r_gpu_jc_tim_k_per_w: f64,
    /// Allowed maximum GPU junction temperature $T_{j,\max}$ [K] (e.g. 358.15 K = 85 °C).
    pub t_j_max_k: f64,
    /// Lumped thermal capacitance of rack cold plates + coolant [J/K] (for failover transients).
    pub c_cold_plate_j_per_k: f64,
    /// Lumped thermal capacitance of GPU silicon packages [J/K].
    pub c_gpu_j_per_k: f64,
}

impl ColdPlateBranchSpec {
    /// Typical 120 kW AI liquid-cooled rack (64 GPUs × ~1.5 kW + host/network, 80% liquid capture).
    pub fn ai_rack_120kw(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            p_it_w: 120_000.0,
            alpha_liq: 0.80,
            n_gpus: 64,
            q_rated_lpm: 140.0,
            dp_rated_pa: 65_000.0,
            quad_share: 0.80,
            ua_rated_w_per_k: 12_000.0,
            flow_exp: 0.80,
            r_gpu_jc_tim_k_per_w: 0.018, // ~27 K rise at 1500 W/GPU
            t_j_max_k: 358.15,           // 85 °C
            c_cold_plate_j_per_k: 95_000.0,
            c_gpu_j_per_k: 4_800.0,
        }
    }

    /// Branch hydraulic coefficients `(k_lin [Pa·s/m³], k_quad [Pa·s²/m⁶])`.
    pub fn hydraulic_coeffs(&self) -> (f64, f64) {
        let q_r = (self.q_rated_lpm / 60_000.0).max(1e-9);
        let lam = self.quad_share.clamp(0.0, 1.0);
        let k_lin = (1.0 - lam) * self.dp_rated_pa / q_r;
        let k_quad = lam * self.dp_rated_pa / (q_r * q_r);
        (k_lin, k_quad)
    }

    /// Branch pressure drop $\Delta p(Q)$ [Pa] for volumetric flow `q_m3s` [m³/s].
    pub fn dp_pa(&self, q_m3s: f64) -> f64 {
        let q = q_m3s.max(0.0);
        let (k_lin, k_quad) = self.hydraulic_coeffs();
        k_lin * q + k_quad * q * q
    }

    /// Inverse branch flow $Q(\Delta p)$ [m³/s] for non-negative `dp_pa` [Pa].
    pub fn flow_m3s_at_dp(&self, dp_pa: f64) -> f64 {
        let dp = dp_pa.max(0.0);
        if dp <= 0.0 {
            return 0.0;
        }
        let (k_lin, k_quad) = self.hydraulic_coeffs();
        if k_quad <= 1e-12 {
            if k_lin > 1e-12 { dp / k_lin } else { 0.0 }
        } else {
            (-k_lin + (k_lin * k_lin + 4.0 * k_quad * dp).sqrt()) / (2.0 * k_quad)
        }
    }

    /// Flow-dependent cold-plate thermal conductance $UA(Q)$ [W/K].
    pub fn ua_at_flow(&self, q_m3s: f64) -> f64 {
        let q_r = (self.q_rated_lpm / 60_000.0).max(1e-9);
        let ratio = (q_m3s / q_r).max(0.02);
        self.ua_rated_w_per_k * ratio.powf(self.flow_exp)
    }
}

/// Facility dry-cooler and waste-heat-reuse heat-pump branch specification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FacilityPlantSpec {
    /// ASHRAE facility-water class (sets design supply temperature).
    pub w_class: AshraeWClass,
    /// Coolant supply temperature entering the rack manifolds $T_{\text{sup}}$ [K].
    pub t_supply_k: f64,
    /// Outdoor dry-bulb ambient temperature $T_{\text{amb}}$ [K] (dead state for exergy).
    pub t_ambient_k: f64,
    /// Dry-cooler fan electrical power per watt of heat rejected to air (e.g. 0.025 W_el/W_th).
    pub dry_cooler_fan_frac: f64,
    /// Residual air-cooling (CRAH + chiller) effective COP for the $(1 - \alpha_{\text{liq}})$ air load.
    pub air_cooling_cop: f64,
    /// Fraction of liquid loop heat routed to the waste-heat-reuse heat pump $f_{\text{reuse}} \in [0, 1]$.
    pub heat_reuse_frac: f64,
    /// District-heating delivery temperature $T_{\text{dh}}$ [K] (e.g. 343.15 K = 70 °C).
    pub t_district_heat_k: f64,
    /// Second-law (Carnot) efficiency $\eta_{\text{II}}$ of the heat-reuse heat pump (typically 0.45–0.55).
    pub hp_carnot_eff: f64,
}

impl Default for FacilityPlantSpec {
    fn default() -> Self {
        Self {
            w_class: AshraeWClass::W4,
            t_supply_k: 308.15,        // 35 °C warm-water supply (W4)
            t_ambient_k: 298.15,       // 25 °C outdoor ambient
            dry_cooler_fan_frac: 0.025,
            air_cooling_cop: 4.0,
            heat_reuse_frac: 0.50,
            t_district_heat_k: 343.15, // 70 °C district heating
            hp_carnot_eff: 0.50,
        }
    }
}

/// Complete multi-rack liquid-cooled AI data-center pod network specification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodNetworkSpec {
    pub racks: Vec<ColdPlateBranchSpec>,
    pub pump: CduPumpSpec,
    /// Number of normally active parallel CDU pumps (e.g. 2 in a 2+1 N+1 CDU).
    pub n_active_pumps: usize,
    /// Number of redundant standby pumps (e.g. 1 in a 2+1 N+1 CDU).
    pub n_standby_pumps: usize,
    /// Common CDU header + plate HX pressure drop [Pa] at `common_q_rated_lpm`.
    pub common_dp_rated_pa: f64,
    pub common_q_rated_lpm: f64,
    /// Coolant density [kg/m³] (e.g. 1025 kg/m³ for PG 30%).
    pub rho_coolant: f64,
    /// Coolant specific heat [J/(kg·K)] (e.g. 3860 J/(kg·K) for PG 30%).
    pub cp_coolant: f64,
    pub plant: FacilityPlantSpec,
}

impl PodNetworkSpec {
    /// Four-rack 480 kW AI liquid cooling pod (4 × 120 kW racks, 2+1 N+1 CDU, PG 30%, W4 supply,
    /// 50% district heat reuse).
    pub fn four_rack_480kw_pod() -> Self {
        let mut r1 = ColdPlateBranchSpec::ai_rack_120kw("Rack1");
        let mut r2 = ColdPlateBranchSpec::ai_rack_120kw("Rack2");
        let mut r3 = ColdPlateBranchSpec::ai_rack_120kw("Rack3");
        let mut r4 = ColdPlateBranchSpec::ai_rack_120kw("Rack4");
        // Slight progressive header branch drop variation across racks 1..4
        r1.dp_rated_pa = 60_000.0;
        r2.dp_rated_pa = 63_000.0;
        r3.dp_rated_pa = 66_000.0;
        r4.dp_rated_pa = 70_000.0;
        Self {
            racks: vec![r1, r2, r3, r4],
            pump: CduPumpSpec::cdu_600kw_default(),
            n_active_pumps: 2,
            n_standby_pumps: 1,
            common_dp_rated_pa: 35_000.0,
            common_q_rated_lpm: 560.0,
            rho_coolant: 1025.0,
            cp_coolant: 3860.0,
            plant: FacilityPlantSpec::default(),
        }
    }

    fn common_k_quad(&self) -> f64 {
        let q_r = (self.common_q_rated_lpm / 60_000.0).max(1e-9);
        self.common_dp_rated_pa / (q_r * q_r)
    }
}

/// Steady-state hydraulic & thermal state of one rack branch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RackSteadyResult {
    pub name: String,
    pub flow_lpm: f64,
    pub q_liq_w: f64,
    pub q_air_w: f64,
    pub t_out_k: f64,
    pub t_cold_plate_k: f64,
    pub t_junction_k: f64,
    /// Chip junction temperature safety margin $T_{j,\max} - T_j$ [K].
    pub junction_margin_k: f64,
}

/// Facility-level pod KPIs (PUE, ERE, junction margins, heat-reuse COP & exergy, energy balance).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodKpis {
    pub total_it_power_w: f64,
    pub total_liq_heat_w: f64,
    pub total_air_heat_w: f64,
    pub pump_elec_power_w: f64,
    pub pump_heat_to_fluid_w: f64,
    pub dry_cooler_heat_w: f64,
    pub dry_cooler_fan_power_w: f64,
    pub air_cooling_elec_power_w: f64,
    pub heat_reuse_evap_w: f64,
    pub heat_reuse_delivered_w: f64,
    pub heat_reuse_hp_elec_w: f64,
    pub heat_reuse_cop: f64,
    /// Exergy rate of delivered district heat $\dot{E}_{x,\text{dh}} = Q_{\text{dh}}(1 - T_0/T_{\text{dh}})$ [W].
    pub heat_reuse_exergy_w: f64,
    /// Exergy efficiency of the heat-reuse branch $\dot{E}_{x,\text{dh}} / (P_{\text{hp}} + \dot{E}_{x,\text{evap}})$ [-].
    pub heat_reuse_exergy_eff: f64,
    /// Power Usage Effectiveness (cooling-inclusive) [-].
    pub pue: f64,
    /// Cooling PUE overhead `PUE - 1` [-].
    pub pue_cooling_contribution: f64,
    /// Energy Reuse Effectiveness `ERE = (P_total - Q_reuse) / P_IT` [-].
    pub ere: f64,
    /// Worst (highest) GPU junction temperature across all racks [K].
    pub worst_junction_k: f64,
    /// Minimum GPU junction safety margin across all racks [K].
    pub min_junction_margin_k: f64,
    /// Relative liquid-loop energy balance error $|Q_{\text{rej}} - (\sum Q_{\text{liq}} + P_{\text{pump,heat}})| / Q_{\text{rej}}$.
    pub energy_balance_rel_err: f64,
}

/// Full steady-state solution of a multi-rack liquid cooling pod.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodSteadySolution {
    pub total_flow_lpm: f64,
    pub manifold_dp_pa: f64,
    pub pump_dp_pa: f64,
    pub t_supply_k: f64,
    pub t_return_k: f64,
    pub racks: Vec<RackSteadyResult>,
    pub kpis: PodKpis,
}

/// Solves the exact parallel hydraulic operating point for arbitrary per-pump speed ratios
/// `pump_speeds` (length = total pumps installed; stopped pumps have speed 0).
/// Returns `(pump_dp_pa, manifold_dp_pa, rack_flows_m3s, pump_flows_m3s)`.
pub fn solve_pod_hydraulics(
    spec: &PodNetworkSpec,
    pump_speeds: &[f64],
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let s_max = pump_speeds.iter().copied().fold(0.0_f64, f64::max);
    let dp_shutoff_max = spec.rho_coolant * G_ACCEL * spec.pump.h0_m * s_max * s_max;
    if dp_shutoff_max <= 1e-6 || spec.racks.is_empty() {
        return (0.0, 0.0, vec![0.0; spec.racks.len()], vec![0.0; pump_speeds.len()]);
    }
    let k_common = spec.common_k_quad();

    // Residual f(dp_pump) = Q_pumps(dp_pump) - Q_network(dp_pump) is strictly decreasing in dp_pump
    let eval_net = |dp_pump: f64| -> (f64, f64, Vec<f64>) {
        // Find dp_br in [0, dp_pump] such that dp_br + k_common * (sum Q_i(dp_br))^2 = dp_pump
        let (mut lo, mut hi) = (0.0, dp_pump);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let q_tot: f64 = spec.racks.iter().map(|r| r.flow_m3s_at_dp(mid)).sum();
            let rhs = mid + k_common * q_tot * q_tot;
            if rhs < dp_pump {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let dp_br = 0.5 * (lo + hi);
        let q_racks: Vec<f64> = spec.racks.iter().map(|r| r.flow_m3s_at_dp(dp_br)).collect();
        let q_tot: f64 = q_racks.iter().sum();
        (q_tot, dp_br, q_racks)
    };

    let (mut lo, mut hi) = (0.0, dp_shutoff_max);
    for _ in 0..72 {
        let mid = 0.5 * (lo + hi);
        let q_p: f64 = pump_speeds
            .iter()
            .map(|&s| spec.pump.flow_m3s_at_dp(s, mid, spec.rho_coolant))
            .sum();
        let (q_n, _, _) = eval_net(mid);
        if q_p > q_n {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dp_pump = 0.5 * (lo + hi);
    let (_, dp_br, q_racks) = eval_net(dp_pump);
    let q_pumps: Vec<f64> = pump_speeds
        .iter()
        .map(|&s| spec.pump.flow_m3s_at_dp(s, dp_pump, spec.rho_coolant))
        .collect();
    (dp_pump, dp_br, q_racks, q_pumps)
}

/// Solves the exact steady-state hydraulic, thermal and KPI balance of `spec` with `active_pumps`
/// running at rated speed (e.g. `spec.n_active_pumps` normal, `spec.n_active_pumps - 1` degraded).
pub fn solve_pod_steady(spec: &PodNetworkSpec, active_pumps: usize) -> PodSteadySolution {
    let pump_speeds = vec![1.0; active_pumps];
    solve_pod_steady_with_speeds(spec, &pump_speeds)
}

/// Solves steady-state hydraulic, thermal and KPI balance for explicit per-pump speed ratios.
pub fn solve_pod_steady_with_speeds(spec: &PodNetworkSpec, pump_speeds: &[f64]) -> PodSteadySolution {
    let (dp_pump, dp_br, q_racks, q_pumps) = solve_pod_hydraulics(spec, pump_speeds);
    let q_tot_m3s: f64 = q_racks.iter().sum();
    let t_sup = spec.plant.t_supply_k;

    // Pump hydraulic, shaft, loss heat, and electrical power
    let mut p_pump_el = 0.0;
    let mut p_pump_heat = 0.0;
    for (&s, &qp) in pump_speeds.iter().zip(&q_pumps) {
        if qp > 1e-12 && s > 1e-6 {
            let p_hyd = qp * dp_pump;
            let eta = spec.pump.hydraulic_eta(qp, s);
            let p_shaft = p_hyd / eta;
            p_pump_heat += spec.pump.heat_frac * (p_shaft - p_hyd);
            p_pump_el += p_shaft / spec.pump.eta_motor.max(0.1);
        }
    }

    let mut racks_out = Vec::with_capacity(spec.racks.len());
    let mut p_it_tot = 0.0;
    let mut q_liq_tot = 0.0;
    let mut q_air_tot = 0.0;
    let mut q_times_t = 0.0;
    let mut worst_tj = f64::NEG_INFINITY;
    let mut min_margin = f64::INFINITY;

    for (r, &qi) in spec.racks.iter().zip(&q_racks) {
        let alpha = r.alpha_liq.clamp(0.0, 1.0);
        let q_liq = alpha * r.p_it_w;
        let q_air = (1.0 - alpha) * r.p_it_w;
        p_it_tot += r.p_it_w;
        q_liq_tot += q_liq;
        q_air_tot += q_air;

        let cap_rate = spec.rho_coolant * spec.cp_coolant * qi;
        let dt_liq = if cap_rate > 1e-9 { q_liq / cap_rate } else { 0.0 };
        let t_out = t_sup + dt_liq;
        let t_mean = t_sup + 0.5 * dt_liq;
        let ua = r.ua_at_flow(qi);
        let t_cp = t_mean + if ua > 1e-9 { q_liq / ua } else { 0.0 };
        let q_per_gpu = q_liq / (r.n_gpus.max(1) as f64);
        let t_j = t_cp + q_per_gpu * r.r_gpu_jc_tim_k_per_w;
        let margin = r.t_j_max_k - t_j;

        q_times_t += qi * t_out;
        worst_tj = worst_tj.max(t_j);
        min_margin = min_margin.min(margin);

        racks_out.push(RackSteadyResult {
            name: r.name.clone(),
            flow_lpm: qi * 60_000.0,
            q_liq_w: q_liq,
            q_air_w: q_air,
            t_out_k: t_out,
            t_cold_plate_k: t_cp,
            t_junction_k: t_j,
            junction_margin_k: margin,
        });
    }

    let c_tot = spec.rho_coolant * spec.cp_coolant * q_tot_m3s;
    let t_ret_pre_pump = if q_tot_m3s > 1e-12 { q_times_t / q_tot_m3s } else { t_sup };
    let t_ret = t_ret_pre_pump + if c_tot > 1e-9 { p_pump_heat / c_tot } else { 0.0 };

    let q_rej_loop = c_tot * (t_ret - t_sup);
    let q_expected = q_liq_tot + p_pump_heat;
    let energy_balance_rel_err = (q_rej_loop - q_expected).abs() / q_expected.max(1.0);

    // Split liquid rejection between dry cooler and waste-heat-reuse heat pump
    let f_reuse = spec.plant.heat_reuse_frac.clamp(0.0, 1.0);
    let q_reuse_evap = f_reuse * q_rej_loop;
    let q_dry_cooler = (1.0 - f_reuse) * q_rej_loop;
    let p_dc_fan = spec.plant.dry_cooler_fan_frac * q_dry_cooler;
    let p_air_el = q_air_tot / spec.plant.air_cooling_cop.max(0.5);

    let t_dh = spec.plant.t_district_heat_k;
    let t_evap_hp = (t_ret - 5.0).min(t_dh - 5.0).max(250.0);
    let cop_carnot = t_dh / (t_dh - t_evap_hp).max(5.0);
    let eta_c = spec.plant.hp_carnot_eff.clamp(0.05, 1.0);
    let cop_hp = (eta_c * cop_carnot).min(cop_carnot).max(1.05_f64.min(cop_carnot));
    let q_dh = if f_reuse > 0.0 {
        q_reuse_evap * cop_hp / (cop_hp - 1.0).max(1e-6)
    } else {
        0.0
    };
    let p_hp_el = (q_dh - q_reuse_evap).max(0.0);

    let t0 = spec.plant.t_ambient_k;
    let ex_dh = q_dh * (1.0 - t0 / t_dh).max(0.0);
    let ex_evap = q_reuse_evap * (1.0 - t0 / t_ret.max(t0)).max(0.0);
    let ex_eff = if p_hp_el + ex_evap > 1e-6 {
        ex_dh / (p_hp_el + ex_evap)
    } else {
        0.0
    };

    let p_cool_el = p_pump_el + p_dc_fan + p_air_el;
    let pue = if p_it_tot > 0.0 { (p_it_tot + p_cool_el) / p_it_tot } else { 1.0 };
    let ere = if p_it_tot > 0.0 {
        (p_it_tot + p_cool_el + p_hp_el - q_dh) / p_it_tot
    } else {
        1.0
    };

    PodSteadySolution {
        total_flow_lpm: q_tot_m3s * 60_000.0,
        manifold_dp_pa: dp_br,
        pump_dp_pa: dp_pump,
        t_supply_k: t_sup,
        t_return_k: t_ret,
        racks: racks_out,
        kpis: PodKpis {
            total_it_power_w: p_it_tot,
            total_liq_heat_w: q_liq_tot,
            total_air_heat_w: q_air_tot,
            pump_elec_power_w: p_pump_el,
            pump_heat_to_fluid_w: p_pump_heat,
            dry_cooler_heat_w: q_dry_cooler,
            dry_cooler_fan_power_w: p_dc_fan,
            air_cooling_elec_power_w: p_air_el,
            heat_reuse_evap_w: q_reuse_evap,
            heat_reuse_delivered_w: q_dh,
            heat_reuse_hp_elec_w: p_hp_el,
            heat_reuse_cop: cop_hp,
            heat_reuse_exergy_w: ex_dh,
            heat_reuse_exergy_eff: ex_eff,
            pue,
            pue_cooling_contribution: pue - 1.0,
            ere,
            worst_junction_k: worst_tj,
            min_junction_margin_k: min_margin,
            energy_balance_rel_err,
        },
    }
}

/// Time series of a redundant CDU N+1 pump failover transient.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodFailoverTrace {
    pub time_s: Vec<f64>,
    pub total_flow_lpm: Vec<f64>,
    pub manifold_dp_pa: Vec<f64>,
    /// Per-rack junction temperature trajectory [K].
    pub rack_junction_k: Vec<Vec<f64>>,
    pub min_flow_lpm: f64,
    pub peak_junction_k: f64,
    pub min_junction_margin_k: f64,
}

/// Simulates a redundant CDU N+1 pump failover: at `t_trip_s`, one active pump trips and coasts
/// down over `t_coast_s` [s]; after detection delay `t_detect_s`, a standby pump ramps from 0 to
/// full speed over `t_ramp_s` [s] (if `spec.n_standby_pumps >= 1`).
pub fn simulate_cdu_pump_failover(
    spec: &PodNetworkSpec,
    t_trip_s: f64,
    t_coast_s: f64,
    t_detect_s: f64,
    t_ramp_s: f64,
    dt_s: f64,
    t_end_s: f64,
) -> PodFailoverTrace {
    let init = solve_pod_steady(spec, spec.n_active_pumps);
    let n_racks = spec.racks.len();
    let mut t_cp: Vec<f64> = init.racks.iter().map(|r| r.t_cold_plate_k).collect();
    let mut t_j: Vec<f64> = init.racks.iter().map(|r| r.t_junction_k).collect();

    let n_steps = ((t_end_s / dt_s).ceil().max(1.0)) as usize;
    let mut time_s = Vec::with_capacity(n_steps + 1);
    let mut total_flow_lpm = Vec::with_capacity(n_steps + 1);
    let mut manifold_dp_pa = Vec::with_capacity(n_steps + 1);
    let mut rack_junction_k: Vec<Vec<f64>> = (0..n_racks).map(|_| Vec::with_capacity(n_steps + 1)).collect();

    let mut min_flow_lpm = init.total_flow_lpm;
    let mut peak_junction_k = init.kpis.worst_junction_k;
    let mut min_junction_margin_k = init.kpis.min_junction_margin_k;

    let n_pumps_tot = spec.n_active_pumps + spec.n_standby_pumps;
    let t_sup = spec.plant.t_supply_k;

    for step in 0..=n_steps {
        let t = (step as f64 * dt_s).min(t_end_s);
        let mut speeds = vec![0.0; n_pumps_tot];
        for p in 0..spec.n_active_pumps {
            if p == 0 && t >= t_trip_s {
                let frac = 1.0 - ((t - t_trip_s) / t_coast_s.max(1e-3)).clamp(0.0, 1.0);
                speeds[p] = frac;
            } else {
                speeds[p] = 1.0;
            }
        }
        if spec.n_standby_pumps > 0 && t >= t_trip_s + t_detect_s {
            let ramp = ((t - (t_trip_s + t_detect_s)) / t_ramp_s.max(1e-3)).clamp(0.0, 1.0);
            speeds[spec.n_active_pumps] = ramp;
        }

        let (_dp_pump, dp_br, q_racks, _) = solve_pod_hydraulics(spec, &speeds);
        let q_tot_lpm: f64 = q_racks.iter().sum::<f64>() * 60_000.0;

        if step > 0 {
            let h = t - time_s[step - 1];
            for i in 0..n_racks {
                let r = &spec.racks[i];
                let q_liq = r.alpha_liq.clamp(0.0, 1.0) * r.p_it_w;
                let ua = r.ua_at_flow(q_racks[i]);
                let c_flow = spec.rho_coolant * spec.cp_coolant * q_racks[i];
                // Effective conductance from cold-plate wall to supply fluid: 1/(1/UA + 1/(2*m_dot*cp))
                let g_eff = if c_flow > 1e-6 {
                    1.0 / (1.0 / ua.max(1e-6) + 1.0 / (2.0 * c_flow))
                } else {
                    0.0
                };
                let g_jc_rack = (r.n_gpus.max(1) as f64) / r.r_gpu_jc_tim_k_per_w.max(1e-6);

                // Implicit 2x2 backward Euler step for (t_j[i], t_cp[i])
                let c_j = r.c_gpu_j_per_k.max(1.0);
                let c_cp = r.c_cold_plate_j_per_k.max(1.0);
                let a11 = c_j / h + g_jc_rack;
                let a12 = -g_jc_rack;
                let a21 = -g_jc_rack;
                let a22 = c_cp / h + g_jc_rack + g_eff;
                let b1 = (c_j / h) * t_j[i] + q_liq;
                let b2 = (c_cp / h) * t_cp[i] + g_eff * t_sup;
                let det = a11 * a22 - a12 * a21;
                t_j[i] = (b1 * a22 - a12 * b2) / det;
                t_cp[i] = (a11 * b2 - b1 * a21) / det;
            }
        }

        time_s.push(t);
        total_flow_lpm.push(q_tot_lpm);
        manifold_dp_pa.push(dp_br);
        min_flow_lpm = min_flow_lpm.min(q_tot_lpm);
        for i in 0..n_racks {
            rack_junction_k[i].push(t_j[i]);
            peak_junction_k = peak_junction_k.max(t_j[i]);
            min_junction_margin_k = min_junction_margin_k.min(spec.racks[i].t_j_max_k - t_j[i]);
        }
    }

    PodFailoverTrace {
        time_s,
        total_flow_lpm,
        manifold_dp_pa,
        rack_junction_k,
        min_flow_lpm,
        peak_junction_k,
        min_junction_margin_k,
    }
}
