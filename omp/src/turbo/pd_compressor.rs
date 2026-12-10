//! Positive-displacement involute scroll & Roots lobe compressor thermodynamic solver.
//!
//! References:
//! - Chen, Y., Halm, N. P., Groll, E. A. & Braun, J. E., "Mathematical modeling of scroll
//!   compressors - Part I: compression process modeling", Int. J. Refrigeration 25(6), 737-750 (2002).
//! - Yanagisawa, T. & Shimizu, T., "Leakage losses with a rolling piston type rotary compressor",
//!   Int. J. Refrigeration 8(2), 75-84 (1985) [Saint-Venant orifice leakage model].

use std::f64::consts::PI;

/// Involute scroll compressor crescent-chamber geometry.
#[derive(Debug, Clone, Copy)]
pub struct ScrollGeometry {
    /// Suction pocket swept volume per revolution (single pair total or single tracked chamber) (m^3).
    pub suction_volume_m3: f64,
    /// Built-in volume compression ratio `r_v = V_suc / V_dis_open` (`> 1.0`).
    pub built_in_volume_ratio: f64,
    /// Angular duration of closed compression prior to central discharge port opening (rad).
    pub compression_angle_rad: f64,
    /// Total shaft crank angle per compression-plus-discharge stroke (rad, typically `2.5 * pi..3.5 * pi`).
    pub total_stroke_angle_rad: f64,
    /// Effective flank gap area `h * delta_f` connecting adjacent pockets (m^2).
    pub flank_leakage_area_m2: f64,
    /// Effective radial tip gap area `L_seal * delta_r` (m^2).
    pub radial_leakage_area_m2: f64,
    /// Leakage orifice discharge coefficient `C_d` (`~0.6..0.7`, `0.0` for ideal zero-leakage).
    pub leakage_cd: f64,
    /// Central discharge port effective flow area `C_d_dis * A_dis` (m^2).
    pub discharge_port_area_m2: f64,
}

impl Default for ScrollGeometry {
    fn default() -> Self {
        Self {
            suction_volume_m3: 32.0e-6, // 32 cm^3/rev compact EV / HVAC scroll
            built_in_volume_ratio: 2.8,
            compression_angle_rad: 1.55 * PI,
            total_stroke_angle_rad: 2.35 * PI,
            flank_leakage_area_m2: 1.8e-7,
            radial_leakage_area_m2: 2.2e-7,
            leakage_cd: 0.65,
            discharge_port_area_m2: 3.5e-5,
        }
    }
}

impl ScrollGeometry {
    /// Constructs scroll pocket parameterization directly from involute physical dimensions.
    ///
    /// Computes orbiting radius `r_o = pi * r_b - wrap_thickness_m` and analytical swept suction
    /// volume `V_suc = 2 * pi * r_o * wrap_height_m * (2 * pi * r_b * (num_wraps - 0.5))`.
    pub fn from_involute(
        base_radius_m: f64,
        wrap_height_m: f64,
        wrap_thickness_m: f64,
        num_wraps: f64,
        built_in_volume_ratio: f64,
        radial_gap_m: f64,
        flank_gap_m: f64,
    ) -> Self {
        let p = 2.0 * PI * base_radius_m;
        let r_o = (0.5 * p - wrap_thickness_m).max(1e-4);
        let suction_volume_m3 = 2.0 * PI * r_o * wrap_height_m * p * (num_wraps - 0.5).max(1.0);
        let flank_area = wrap_height_m * flank_gap_m.max(0.0);
        let seal_len = 2.0 * PI * base_radius_m * (num_wraps - 0.5).max(1.0);
        let radial_area = seal_len * radial_gap_m.max(0.0);
        let comp_angle = 2.0 * PI * (1.0 - 1.0 / built_in_volume_ratio.max(1.1)).clamp(0.4, 0.9);
        Self {
            suction_volume_m3,
            built_in_volume_ratio: built_in_volume_ratio.max(1.05),
            compression_angle_rad: comp_angle,
            total_stroke_angle_rad: comp_angle + 0.85 * PI,
            flank_leakage_area_m2: flank_area,
            radial_leakage_area_m2: radial_area,
            leakage_cd: 0.65,
            discharge_port_area_m2: (0.12 * p * wrap_height_m).max(1e-6),
        }
    }

    /// Analytical crescent pocket `(volume_m3, dV_dtheta_m3_rad)` at crank angle `theta in [0, total_stroke_angle_rad]`.
    ///
    /// Strictly monotonically decreases from `V_suc` at `theta = 0` through `V_suc / r_v` at
    /// `theta = compression_angle_rad` to minimum clearance volume `V_dead` at stroke end.
    pub fn pocket_volume(&self, theta_rad: f64) -> (f64, f64) {
        let v_s = self.suction_volume_m3;
        let v_dis_open = v_s / self.built_in_volume_ratio.max(1.01);
        let v_dead = 0.03 * v_s;
        let th = theta_rad.clamp(0.0, self.total_stroke_angle_rad);

        if th <= self.compression_angle_rad {
            let slope = -(v_s - v_dis_open) / self.compression_angle_rad.max(1e-6);
            (v_s + slope * th, slope)
        } else {
            let rem = (self.total_stroke_angle_rad - self.compression_angle_rad).max(1e-6);
            let s = (th - self.compression_angle_rad) / rem;
            // Smooth cosine taper from v_dis_open down to dead clearance volume during discharge expulsion.
            let v = v_dead + 0.5 * (v_dis_open - v_dead) * (1.0 + (PI * s).cos());
            let dv = -0.5 * (v_dis_open - v_dead) * (PI / rem) * (PI * s).sin();
            (v, dv)
        }
    }
}

/// Roots two-lobe / tri-lobe positive-displacement blower geometry.
#[derive(Debug, Clone, Copy)]
pub struct RootsLobeGeometry {
    /// Total lobe transfer pocket volume per revolution (m^3).
    pub displacement_volume_m3: f64,
    /// Number of lobes per rotor (`2` or `3`).
    pub num_lobes: usize,
    /// Total rotor-to-housing + interlobe effective clearance leakage area (m^2).
    pub leakage_area_m2: f64,
    pub leakage_cd: f64,
}

impl Default for RootsLobeGeometry {
    fn default() -> Self {
        Self {
            displacement_volume_m3: 1.5e-4,
            num_lobes: 3,
            leakage_area_m2: 4.5e-6,
            leakage_cd: 0.62,
        }
    }
}

/// Selector between scroll and Roots positive-displacement compressor kinematics.
#[derive(Debug, Clone, Copy)]
pub enum CompressorKind {
    Scroll(ScrollGeometry),
    Roots(RootsLobeGeometry),
}

/// Working fluid and operating boundary conditions for positive-displacement compressor.
#[derive(Debug, Clone, Copy)]
pub struct PdCompressorConfig {
    pub kind: CompressorKind,
    /// Specific gas constant `R` (J/(kg*K), e.g. `287.058` for dry air, `81.49` for R-134a vapor approx).
    pub r_gas: f64,
    /// Isentropic exponent `gamma = c_p / c_v` (-).
    pub gamma: f64,
    /// Suction manifold pressure (Pa) and temperature (K).
    pub p_suction_pa: f64,
    pub t_suction_k: f64,
    /// Discharge plenum pressure (Pa).
    pub p_discharge_pa: f64,
    /// Shaft rotational speed (RPM).
    pub rpm: f64,
}

impl Default for PdCompressorConfig {
    fn default() -> Self {
        Self {
            kind: CompressorKind::Scroll(ScrollGeometry::default()),
            r_gas: 287.058,
            gamma: 1.4,
            p_suction_pa: 101_325.0,
            t_suction_k: 298.15,
            p_discharge_pa: 405_300.0,
            rpm: 3600.0,
        }
    }
}

/// Full cycle indicator diagram and thermodynamic performance summary.
#[derive(Debug, Clone)]
pub struct PdCompressorCycleResult {
    pub crank_angle_rad: Vec<f64>,
    pub volume_m3: Vec<f64>,
    pub pressure_pa: Vec<f64>,
    pub temperature_k: Vec<f64>,
    /// Delivered net mass flow rate (kg/s).
    pub mass_flow_kg_s: f64,
    /// Ideal trapped suction mass flow rate `rho_suc * V_disp * N_rps` (kg/s).
    pub ideal_mass_flow_kg_s: f64,
    /// Indicated cycle work per shaft revolution (J/rev).
    pub indicated_work_j_per_rev: f64,
    /// Shaft indicated power (W).
    pub indicated_power_w: f64,
    /// Volumetric efficiency `eta_vol = m_dot_actual / m_dot_ideal` (-).
    pub volumetric_efficiency: f64,
    /// Adiabatic (isentropic) indicated efficiency `W_isen / W_indicated` (-).
    pub adiabatic_efficiency: f64,
    /// Discharge gas bulk temperature (K).
    pub t_discharge_k: f64,
}

/// Point on a compressor pressure-ratio / speed efficiency map.
#[derive(Debug, Clone, Copy)]
pub struct CompressorEfficiencyPoint {
    pub pressure_ratio: f64,
    pub rpm: f64,
    pub mass_flow_kg_s: f64,
    pub volumetric_efficiency: f64,
    pub adiabatic_efficiency: f64,
    pub indicated_power_w: f64,
}

/// Saint-Venant / Wantzel isentropic compressible mass flow rate through orifice area `cd_area`.
fn saint_venant_mdot(p_up: f64, t_up: f64, p_dn: f64, cd_area: f64, r_gas: f64, gamma: f64) -> f64 {
    if cd_area <= 0.0 || p_up <= p_dn {
        return 0.0;
    }
    let crit = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0));
    let pr = (p_dn / p_up).clamp(1e-6, 1.0);
    let psi = if pr <= crit {
        gamma.sqrt() * (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    } else {
        (2.0 * gamma / (gamma - 1.0) * (pr.powf(2.0 / gamma) - pr.powf((gamma + 1.0) / gamma)))
            .max(0.0)
            .sqrt()
    };
    cd_area * p_up / (r_gas * t_up).max(1.0).sqrt() * psi
}

/// Simulates positive-displacement scroll or Roots compression cycle via RK4 first-law ODE.
///
/// For closed scroll compression (`leakage_cd = 0`) over `theta in [0, compression_angle_rad]`,
/// reproduces exact isentropic relation `p * V^gamma = const` to ODE truncation accuracy.
pub fn simulate_pd_compressor_cycle(
    cfg: &PdCompressorConfig,
    n_steps: usize,
) -> Result<PdCompressorCycleResult, String> {
    if cfg.rpm <= 0.0 || cfg.gamma <= 1.0 || cfg.r_gas <= 0.0 {
        return Err("Invalid compressor speed or ideal gas properties".into());
    }
    let omega = 2.0 * PI * cfg.rpm / 60.0;
    let cv = cfg.r_gas / (cfg.gamma - 1.0);
    let cp = cfg.gamma * cv;

    match cfg.kind {
        CompressorKind::Roots(roots) => {
            // Quasi-steady Roots lobe cycle: constant pocket volume exposed to backflow from P_dis,
            // plus steady leakage bypass across tip/interlobe gaps.
            let ns = n_steps.max(64);
            let mut crank_angle_rad = Vec::with_capacity(ns + 1);
            let mut volume_m3 = Vec::with_capacity(ns + 1);
            let mut pressure_pa = Vec::with_capacity(ns + 1);
            let mut temperature_k = Vec::with_capacity(ns + 1);

            let t_dis_isen = cfg.t_suction_k
                * (cfg.p_discharge_pa / cfg.p_suction_pa)
                    .max(1.0)
                    .powf((cfg.gamma - 1.0) / cfg.gamma);
            let v_p = roots.displacement_volume_m3;
            for i in 0..=ns {
                let th = 2.0 * PI * i as f64 / ns as f64;
                crank_angle_rad.push(th);
                volume_m3.push(v_p);
                let frac = (th / (0.15 * PI)).min(1.0);
                let p = cfg.p_suction_pa + (cfg.p_discharge_pa - cfg.p_suction_pa) * (0.5 - 0.5 * (PI * frac).cos());
                pressure_pa.push(p);
                temperature_k.push(cfg.t_suction_k + (t_dis_isen - cfg.t_suction_k) * frac);
            }

            let m_dot_ideal = (cfg.p_suction_pa / (cfg.r_gas * cfg.t_suction_k))
                * roots.displacement_volume_m3
                * (cfg.rpm / 60.0);
            let m_leak = saint_venant_mdot(
                cfg.p_discharge_pa,
                t_dis_isen,
                cfg.p_suction_pa,
                roots.leakage_cd * roots.leakage_area_m2,
                cfg.r_gas,
                cfg.gamma,
            );
            let m_dot_actual = (m_dot_ideal - m_leak).max(0.0);
            let indicated_work_j_per_rev = roots.displacement_volume_m3 * (cfg.p_discharge_pa - cfg.p_suction_pa).max(0.0);
            let indicated_power_w = indicated_work_j_per_rev * (cfg.rpm / 60.0);
            let w_dot_isen = m_dot_actual * cp * cfg.t_suction_k
                * ((cfg.p_discharge_pa / cfg.p_suction_pa).max(1.0).powf((cfg.gamma - 1.0) / cfg.gamma) - 1.0);

            Ok(PdCompressorCycleResult {
                crank_angle_rad,
                volume_m3,
                pressure_pa,
                temperature_k,
                mass_flow_kg_s: m_dot_actual,
                ideal_mass_flow_kg_s: m_dot_ideal,
                indicated_work_j_per_rev,
                indicated_power_w,
                volumetric_efficiency: (m_dot_actual / m_dot_ideal.max(1e-18)).clamp(0.0, 1.0),
                adiabatic_efficiency: if indicated_power_w > 1e-9 {
                    (w_dot_isen / indicated_power_w).clamp(0.0, 1.0)
                } else {
                    0.0
                },
                t_discharge_k: t_dis_isen,
            })
        }

        CompressorKind::Scroll(scroll) => {
            let ns = n_steps.max(120);
            let dtheta = scroll.total_stroke_angle_rad / ns as f64;
            let cd_a_leak = scroll.leakage_cd * (scroll.flank_leakage_area_m2 + scroll.radial_leakage_area_m2);

            let mut m = cfg.p_suction_pa * scroll.suction_volume_m3 / (cfg.r_gas * cfg.t_suction_k);
            let m_trapped_initial = m;
            let mut temp = cfg.t_suction_k;
            let t_dis_est = cfg.t_suction_k
                * (cfg.p_discharge_pa / cfg.p_suction_pa)
                    .max(1.0)
                    .powf((cfg.gamma - 1.0) / cfg.gamma);

            let mut crank_angle_rad = Vec::with_capacity(ns + 1);
            let mut volume_m3 = Vec::with_capacity(ns + 1);
            let mut pressure_pa = Vec::with_capacity(ns + 1);
            let mut temperature_k = Vec::with_capacity(ns + 1);

            let mut m_discharged = 0.0_f64;
            let mut m_leaked_to_suction = 0.0_f64;

            let rhs = |th: f64, mass: f64, t_k: f64| -> (f64, f64, f64, f64) {
                let (v, dv_dth) = scroll.pocket_volume(th);
                let p = (mass * cfg.r_gas * t_k / v.max(1e-12)).max(1.0);

                // Radial & flank leakage out to downstream low-pressure suction / adjacent pocket (approx P_suc).
                let md_leak_out = saint_venant_mdot(p, t_k, cfg.p_suction_pa, cd_a_leak, cfg.r_gas, cfg.gamma);
                // Mild radial/flank leakage in from discharge chamber (approx P_dis or 0.5*cd_a_leak).
                let md_leak_in = if th < scroll.compression_angle_rad {
                    saint_venant_mdot(
                        cfg.p_discharge_pa,
                        t_dis_est,
                        p,
                        0.45 * cd_a_leak,
                        cfg.r_gas,
                        cfg.gamma,
                    )
                } else {
                    0.0
                };

                // Discharge port flow active when theta >= compression_angle_rad (with check-valve preventing backflow or full port opening)
                let (md_port_in, md_port_out) = if th >= scroll.compression_angle_rad {
                    let s = ((th - scroll.compression_angle_rad) / (0.15 * PI)).min(1.0);
                    let a_eff = scroll.discharge_port_area_m2 * s;
                    if p >= cfg.p_discharge_pa {
                        (
                            0.0,
                            saint_venant_mdot(p, t_k, cfg.p_discharge_pa, a_eff, cfg.r_gas, cfg.gamma),
                        )
                    } else {
                        // Backflow at under-compression if discharge plenum > pocket pressure when port opens
                        (
                            saint_venant_mdot(
                                cfg.p_discharge_pa,
                                t_dis_est,
                                p,
                                a_eff,
                                cfg.r_gas,
                                cfg.gamma,
                            ),
                            0.0,
                        )
                    }
                } else {
                    (0.0, 0.0)
                };

                let dm_dt = md_leak_in + md_port_in - md_leak_out - md_port_out;
                // First law open system: m * cv * dT/dt = md_in * (h_in - u) - md_out * R * T - P * dV/dt
                let u = cv * t_k;
                let h_leak_in = cp * t_dis_est;
                let e_dot = md_leak_in * (h_leak_in - u)
                    + md_port_in * (h_leak_in - u)
                    - (md_leak_out + md_port_out) * (cp * t_k - u)
                    - p * (dv_dth * omega);
                let dt_dt = e_dot / (mass.max(1e-12) * cv);

                (
                    dm_dt / omega,
                    dt_dt / omega,
                    (md_port_out - md_port_in) / omega,
                    md_leak_out / omega,
                )
            };

            for step in 0..=ns {
                let th = step as f64 * dtheta;
                let (v, _) = scroll.pocket_volume(th);
                let p = m * cfg.r_gas * temp / v.max(1e-12);
                crank_angle_rad.push(th);
                volume_m3.push(v);
                pressure_pa.push(p);
                temperature_k.push(temp);

                if step < ns {
                    let (km1, kt1, kd1, kl1) = rhs(th, m, temp);
                    let (km2, kt2, kd2, kl2) = rhs(th + 0.5 * dtheta, m + 0.5 * dtheta * km1, temp + 0.5 * dtheta * kt1);
                    let (km3, kt3, kd3, kl3) = rhs(th + 0.5 * dtheta, m + 0.5 * dtheta * km2, temp + 0.5 * dtheta * kt2);
                    let (km4, kt4, kd4, kl4) = rhs(th + dtheta, m + dtheta * km3, temp + dtheta * kt3);

                    m = (m + dtheta * (km1 + 2.0 * km2 + 2.0 * km3 + km4) / 6.0).max(1e-12);
                    temp = (temp + dtheta * (kt1 + 2.0 * kt2 + 2.0 * kt3 + kt4) / 6.0).max(50.0);
                    m_discharged += dtheta * (kd1 + 2.0 * kd2 + 2.0 * kd3 + kd4) / 6.0;
                    m_leaked_to_suction += dtheta * (kl1 + 2.0 * kl2 + 2.0 * kl3 + kl4) / 6.0;
                }
            }

            // Indicated p-V cycle work: compression/expulsion work minus suction work at P_suc and dead-volume re-expansion
            // W_ind = -sum (0.5*(P_i + P_{i+1}) * (V_{i+1} - V_i)) - P_suc * (V_suc - V_dead)
            let mut pv_int = 0.0;
            for w in pressure_pa.windows(2).zip(volume_m3.windows(2)) {
                let (pw, vw) = w;
                pv_int += -0.5 * (pw[0] + pw[1]) * (vw[1] - vw[0]);
            }
            let v_dead = *volume_m3.last().unwrap_or(&0.0);
            let indicated_work_j_per_rev = (pv_int - cfg.p_suction_pa * (scroll.suction_volume_m3 - v_dead)).max(0.0);

            let rev_per_s = cfg.rpm / 60.0;
            let ideal_mass_flow_kg_s = m_trapped_initial * rev_per_s;
            let m_dead_residual = m;
            let net_delivered_per_rev = (m_trapped_initial - m_dead_residual - m_leaked_to_suction)
                .clamp(0.0, m_discharged.max(m_trapped_initial - m_dead_residual));
            let mass_flow_kg_s = (net_delivered_per_rev * rev_per_s).clamp(0.0, ideal_mass_flow_kg_s);
            let indicated_power_w = indicated_work_j_per_rev * rev_per_s;
            let w_dot_isen = mass_flow_kg_s
                * cp
                * cfg.t_suction_k
                * ((cfg.p_discharge_pa / cfg.p_suction_pa)
                    .max(1.0)
                    .powf((cfg.gamma - 1.0) / cfg.gamma)
                    - 1.0);
            let t_dis_final = *temperature_k.last().unwrap_or(&cfg.t_suction_k);

            Ok(PdCompressorCycleResult {
                crank_angle_rad,
                volume_m3,
                pressure_pa,
                temperature_k,
                mass_flow_kg_s,
                ideal_mass_flow_kg_s,
                indicated_work_j_per_rev,
                indicated_power_w,
                volumetric_efficiency: (mass_flow_kg_s / ideal_mass_flow_kg_s.max(1e-18)).clamp(0.0, 1.0),
                adiabatic_efficiency: if indicated_power_w > 1e-9 {
                    (w_dot_isen / indicated_power_w).clamp(0.0, 1.05)
                } else {
                    0.0
                },
                t_discharge_k: t_dis_final,
            })
        }
    }
}

/// Evaluates volumetric & adiabatic efficiency map across pressure ratios and shaft speeds.
pub fn evaluate_efficiency_map(
    base: &PdCompressorConfig,
    pressure_ratios: &[f64],
    rpms: &[f64],
) -> Result<Vec<CompressorEfficiencyPoint>, String> {
    let mut pts = Vec::with_capacity(pressure_ratios.len() * rpms.len());
    for &rp in pressure_ratios {
        for &rpm in rpms {
            let mut cfg = *base;
            cfg.p_discharge_pa = base.p_suction_pa * rp.max(1.01);
            cfg.rpm = rpm;
            let res = simulate_pd_compressor_cycle(&cfg, 180)?;
            pts.push(CompressorEfficiencyPoint {
                pressure_ratio: rp,
                rpm,
                mass_flow_kg_s: res.mass_flow_kg_s,
                volumetric_efficiency: res.volumetric_efficiency,
                adiabatic_efficiency: res.adiabatic_efficiency,
                indicated_power_w: res.indicated_power_w,
            });
        }
    }
    Ok(pts)
}
