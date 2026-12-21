//! Civilian Taylor anvil calibration and automotive / EV thin-walled crash-tube
//! progressive axial folding crush solver.
//!
//! References:
//! - Taylor, G. I., "Dynamic yield stress determination via flat-ended cylinder anvil impact",
//!   Proc. R. Soc. Lond. A 194, 289-299 (1948) [standard high-rate material characterization].
//! - Wilkins, M. L. & Guinan, M. W., "Impact of cylinders on a rigid boundary",
//!   J. Appl. Phys. 44(3), 1200-1206 (1973).
//! - Abramowicz, W. & Jones, N., "Dynamic axial crushing of square tubes",
//!   Int. J. Impact Eng. 2(2), 179-208 (1984).
//! - Abramowicz, W. & Jones, N., "Dynamic axial crushing of circular tubes",
//!   Int. J. Impact Eng. 2(3), 263-281 (1984).

use std::f64::consts::PI;

use crate::impact::johnson_cook::JohnsonCookParams;

/// Taylor anvil impact cylinder calibration configuration (standard high-rate material testing).
#[derive(Debug, Clone, Copy)]
pub struct TaylorImpactConfig {
    pub material: JohnsonCookParams,
    /// Initial cylinder length `L_0` (m).
    pub length_0_m: f64,
    /// Initial cylinder diameter `D_0` (m).
    pub diameter_0_m: f64,
    /// Axial rigid-anvil impact speed `V_0` (m/s).
    pub impact_velocity_m_s: f64,
    /// Undeformed plastic hinge stand-off fraction `h / L_0` (Wilkins-Guinan default `0.12`).
    pub wilkins_h_frac: f64,
    /// Effective dynamic flow strain used for J-C dynamic flow stress calibration (default `0.30`).
    pub cal_plastic_strain: f64,
}

impl Default for TaylorImpactConfig {
    fn default() -> Self {
        Self {
            material: JohnsonCookParams::ofhc_copper(),
            length_0_m: 0.0254,
            diameter_0_m: 0.00762,
            impact_velocity_m_s: 150.0,
            wilkins_h_frac: 0.12,
            cal_plastic_strain: 0.30,
        }
    }
}

/// Summary of 1D Taylor momentum ODE and Wilkins-Guinan anvil calibration impact.
#[derive(Debug, Clone, Copy)]
pub struct TaylorImpactResult {
    /// Dynamic flow stress `Y_dyn` evaluated from Johnson-Cook model at test rate (Pa).
    pub dynamic_flow_stress_pa: f64,
    /// Integrated Taylor (1948) deformed final length `L_f` (m).
    pub final_length_m: f64,
    /// Dimensionless remaining length ratio `L_f / L_0` from 1D Taylor momentum ODE.
    pub length_ratio_lf_l0: f64,
    /// Wilkins-Guinan (1973) closed-form length ratio `(h + (L_0 - h) * exp(-rho*V0^2/(2*Y_d))) / L_0`.
    pub wilkins_length_ratio_lf_l0: f64,
    /// Undeformed rear-section length ratio `X / L_0`.
    pub undeformed_rear_ratio: f64,
    /// Deformed mushroom foot diameter ratio `D_f / D_0 = sqrt(1 + V_0 / v_p(V_0))` from
    /// incompressible plastic-front mass conservation (`-> 1.0` as `V_0 -> 0`).
    pub mushroom_diameter_ratio: f64,
    /// Total impact deceleration duration (s).
    pub stop_time_s: f64,
    /// Initial kinetic energy `0.5 * m * V_0^2` (J).
    pub kinetic_energy_j: f64,
    /// Time-integrated plastic work dissipated in deceleration ODE (J).
    pub plastic_work_j: f64,
    pub energy_balance_rel_err: f64,
}

/// Integrates the 1D Taylor (1948) rigid-plastic anvil-impact momentum and plastic-wave equations
/// (`du/dt = -Y_d / (rho * x)`, `dx/dt = -(u + v)`, `dh/dt = v`, where `v*(u + v) = Y_d / rho`)
/// alongside the Wilkins-Guinan (1973) closed-form length relation and incompressible mushroom radius.
///
/// The dynamic flow stress `Y_d` is computed as the strain-history-averaged Johnson-Cook flow stress
/// with adiabatic Taylor-Quinney heating (`dT = beta_tq * sigma_eq * d_eps / (rho * cp)`) integrated
/// over `[0, eps_bar]`, where `eps_bar = 0.5 * ln(L_0 / L_f)` is converged via fixed-point iteration
/// against the Taylor ODE length ratio `L_f / L_0`.
pub fn simulate_taylor_anvil_impact(cfg: &TaylorImpactConfig, n_steps: usize) -> TaylorImpactResult {
    let v0 = cfg.impact_velocity_m_s.max(0.0);
    let rho = cfg.material.rho_kg_m3.max(1.0);
    let char_rate = (v0 / cfg.length_0_m.max(1e-4)).max(1.0);
    let inv_rho_cp = if cfg.material.beta_tq > 0.0 && rho * cfg.material.cp_j_kg_k > 0.0 {
        cfg.material.beta_tq / (rho * cfg.material.cp_j_kg_k)
    } else {
        0.0
    };
    let area0 = 0.25 * PI * cfg.diameter_0_m * cfg.diameter_0_m;
    let mass_total = rho * area0 * cfg.length_0_m;
    let ke0 = 0.5 * mass_total * v0 * v0;
    let ns = n_steps.max(1000);

    // Helper integrating the 1D Taylor (1948) rigid-plastic ODE for a candidate dynamic flow stress y_d.
    let integrate_ode = |y_d: f64, record_work: bool| -> (f64, f64, f64, f64, f64) {
        let cp2 = (y_d / rho).max(1e-6);
        let wave_speed = |u: f64| -> f64 { 0.5 * ((u * u + 4.0 * cp2).sqrt() - u) };
        let t_est = 1.5 * cfg.length_0_m * v0 / cp2;
        let dt = (t_est / ns as f64).max(1e-10);
        let mut u = v0;
        let mut x = cfg.length_0_m;
        let mut h_plast = 0.0_f64;
        let mut t_stop = 0.0_f64;
        let mut work = 0.0_f64;
        for _ in 0..(ns * 4) {
            if u <= 1e-7 || x <= 1e-8 * cfg.length_0_m {
                break;
            }
            let du1 = -cp2 / x;
            let step_dt = if u + du1 * dt <= 0.0 { (-u / du1).min(dt) } else { dt };
            let vp1 = wave_speed(u);
            let dx1 = -(u + vp1);
            let u_mid = (u + 0.5 * step_dt * du1).max(0.0);
            let x_mid = (x + 0.5 * step_dt * dx1).max(1e-8 * cfg.length_0_m);
            let du2 = -cp2 / x_mid;
            let vp2 = wave_speed(u_mid);
            let dx2 = -(u_mid + vp2);
            let u_next = (u + step_dt * du2).max(0.0);
            if record_work {
                // Across the plastic front, mass dm = rho * A0 * (u + vp) * dt loses KE 0.5 * dm * u^2,
                // while the rear rod decelerates against force Y_d * A0 doing Y_d * A0 * u * dt work.
                let f_rear = y_d * area0;
                let dm_front = rho * area0 * (u_mid + vp2) * step_dt;
                work += f_rear * u_mid * step_dt + 0.5 * dm_front * u_mid * u_mid;
            }
            x = (x + step_dt * dx2).max(0.0);
            h_plast += step_dt * vp2;
            u = u_next;
            t_stop += step_dt;
        }
        let d_ratio = if v0 > 0.0 { (1.0 + v0 / wave_speed(v0)).sqrt() } else { 1.0 };
        (x, h_plast, d_ratio, t_stop, work)
    };

    // Strain-history-averaged adiabatic Johnson-Cook flow stress over [0, eps_bar].
    let avg_adiabatic_flow_stress = |eps_bar: f64| -> f64 {
        let ep_end = eps_bar.max(1e-4);
        let n_quad = 64usize;
        let dep = ep_end / n_quad as f64;
        let mut temp_k = cfg.material.t_ref_k;
        let mut sum = 0.0_f64;
        for k in 0..n_quad {
            let ep_k = (k as f64 + 0.5) * dep;
            let sig_k = cfg.material.flow_stress(ep_k, char_rate, temp_k);
            temp_k += sig_k * dep * inv_rho_cp;
            sum += sig_k;
        }
        (sum / n_quad as f64).max(1.0)
    };

    // Fixed-point solve for self-consistent average compressive true strain eps_bar = 0.5 * ln(L_0 / L_f).
    let mut y_dyn = avg_adiabatic_flow_stress(cfg.cal_plastic_strain.max(1e-4));
    if v0 > 0.0 {
        for _ in 0..16 {
            let (x_tmp, h_tmp, _, _, _) = integrate_ode(y_dyn, false);
            let lf_tmp = ((x_tmp + h_tmp) / cfg.length_0_m).clamp(0.05, 1.0);
            let eps_bar = 0.5 * (1.0 / lf_tmp).ln();
            let y_next = avg_adiabatic_flow_stress(eps_bar);
            if (y_next - y_dyn).abs() <= 1e-6 * y_dyn.max(1.0) {
                y_dyn = y_next;
                break;
            }
            y_dyn = y_next;
        }
    } else {
        y_dyn = cfg.material.flow_stress(0.0, char_rate, cfg.material.t_ref_k).max(1.0);
    }

    let u_star = rho * v0 * v0 / (2.0 * y_dyn.max(1.0));
    let h_wg = cfg.wilkins_h_frac.clamp(0.0, 0.3) * cfg.length_0_m;
    let wilkins_length_ratio_lf_l0 = (h_wg + (cfg.length_0_m - h_wg) * (-u_star).exp()) / cfg.length_0_m;

    let (x, h_plast, d_ratio_impact, t_stop, work) = integrate_ode(y_dyn, true);
    let final_length_m = x + h_plast;
    let lf_l0 = (final_length_m / cfg.length_0_m).clamp(0.05, 1.0);
    let undeformed_rear_ratio = (x / cfg.length_0_m).clamp(0.0, 1.0);

    TaylorImpactResult {
        dynamic_flow_stress_pa: y_dyn,
        final_length_m,
        length_ratio_lf_l0: lf_l0,
        wilkins_length_ratio_lf_l0,
        undeformed_rear_ratio,
        mushroom_diameter_ratio: d_ratio_impact,
        stop_time_s: t_stop,
        kinetic_energy_j: ke0,
        plastic_work_j: work,
        energy_balance_rel_err: if ke0 > 0.0 { (work - ke0).abs() / ke0 } else { 0.0 },
    }
}

/// Thin-walled automotive / EV crash-tube cross-section geometry.
#[derive(Debug, Clone, Copy)]
pub enum CrashTubeGeometry {
    /// Square box section of outer/mean side width `side_c_m` and wall thickness `thickness_m`.
    SquareBox { side_c_m: f64, thickness_m: f64, length_m: f64 },
    /// Circular crash can of mean diameter `diameter_m` and wall thickness `thickness_m`.
    Circular { diameter_m: f64, thickness_m: f64, length_m: f64 },
}

impl CrashTubeGeometry {
    /// Tube metal cross-sectional area (m^2).
    pub fn cross_section_area(&self) -> f64 {
        match *self {
            CrashTubeGeometry::SquareBox { side_c_m, thickness_m, .. } => 4.0 * side_c_m * thickness_m,
            CrashTubeGeometry::Circular { diameter_m, thickness_m, .. } => PI * diameter_m * thickness_m,
        }
    }

    pub fn length_m(&self) -> f64 {
        match *self {
            CrashTubeGeometry::SquareBox { length_m, .. } | CrashTubeGeometry::Circular { length_m, .. } => length_m,
        }
    }
}

/// Abramowicz-Jones (1984) quasi-static mean axial crush force for a square box tube:
/// `P_m = 52.22 * M_0 * (c / t)^(1/3) = 13.055 * sigma_0 * t^2 * (c / t)^(1/3)`.
pub fn abramowicz_jones_square_mean_force(sigma_0_pa: f64, side_c_m: f64, thickness_m: f64) -> f64 {
    let m0 = 0.25 * sigma_0_pa * thickness_m * thickness_m;
    52.22 * m0 * (side_c_m / thickness_m.max(1e-6)).cbrt()
}

/// Abramowicz-Jones (1984) mean axial crush force for a circular tube:
/// `P_m = (20.79 * sqrt(D / t) + 11.90) * M_0`, `M_0 = 0.25 * sigma_0 * t^2`.
pub fn circular_tube_mean_force(sigma_0_pa: f64, diameter_m: f64, thickness_m: f64) -> f64 {
    let m0 = 0.25 * sigma_0_pa * thickness_m * thickness_m;
    (20.79 * (diameter_m / thickness_m.max(1e-6)).sqrt() + 11.90) * m0
}

/// Configuration for rigid-barrier / sled axial crash-tube impact simulation.
#[derive(Debug, Clone, Copy)]
pub struct CrashSledConfig {
    pub geometry: CrashTubeGeometry,
    pub material: JohnsonCookParams,
    /// Impactor / vehicle corner mass (kg).
    pub sled_mass_kg: f64,
    /// Initial crash velocity `V_0` (m/s, e.g. 15.6 m/s = 56 km/h NCAP barrier test).
    pub impact_velocity_m_s: f64,
    /// Initial elastic buckling peak-to-mean multiplier (typically `1.35..2.0`, reduced with crash beads/triggers).
    pub trigger_peak_ratio: f64,
    /// Number of progressive plastic folding lobes over `length_m` (used for fold ripple shaping).
    pub fold_wavelength_m: f64,
}

impl Default for CrashSledConfig {
    /// Typical EV front-rail aluminum Al 6061-T6 crash box impact (~350 kg corner mass at 15.5 m/s).
    fn default() -> Self {
        Self {
            geometry: CrashTubeGeometry::SquareBox { side_c_m: 0.080, thickness_m: 0.0025, length_m: 0.400 },
            material: JohnsonCookParams::al_6061_t6(),
            sled_mass_kg: 350.0,
            impact_velocity_m_s: 15.5,
            trigger_peak_ratio: 1.45,
            fold_wavelength_m: 0.055,
        }
    }
}

/// Time-history and energy-absorption scorecard of axial progressive crush event.
#[derive(Debug, Clone)]
pub struct CrushSimulationResult {
    pub time_s: Vec<f64>,
    pub crush_stroke_m: Vec<f64>,
    pub velocity_m_s: Vec<f64>,
    pub crush_force_n: Vec<f64>,
    pub deceleration_g: Vec<f64>,
    /// Quasi-static Abramowicz-Jones mean crush force `P_m` (N).
    pub static_mean_force_n: f64,
    /// Dynamic time-averaged crush force `E_abs / stroke_max` (N).
    pub dynamic_mean_force_n: f64,
    pub peak_force_n: f64,
    pub peak_to_mean_ratio: f64,
    pub max_crush_stroke_m: f64,
    /// Crush efficiency `stroke_max / length_m`.
    pub stroke_efficiency: f64,
    /// Specific Energy Absorption `SEA = E_absorbed / m_crushed` (J/kg).
    pub sea_j_per_kg: f64,
    /// Initial kinetic energy `0.5 * m * V_0^2` (J).
    pub initial_ke_j: f64,
    /// Residual kinetic energy at bottom-out or stop (J).
    pub final_ke_j: f64,
    /// Integrated force-displacement work `int F dx` (J).
    pub absorbed_energy_j: f64,
    /// Relative energy error `|(E_abs + KE_f) - KE_0| / KE_0`.
    pub energy_balance_rel_err: f64,
}

/// Integrates progressive axial crash-tube crushing against rigid barrier using Velocity-Verlet.
pub fn simulate_crash_tube_impact(cfg: &CrashSledConfig, dt_s: f64) -> Result<CrushSimulationResult, String> {
    if cfg.sled_mass_kg <= 0.0 || cfg.impact_velocity_m_s <= 0.0 || dt_s <= 0.0 {
        return Err("sled_mass_kg, impact_velocity_m_s, and dt_s must be positive".into());
    }
    let tube_len = cfg.geometry.length_m();
    let max_fold_stroke = 0.78 * tube_len; // lock-up / bottom-out densification stroke ~ 78% of initial length

    // Equivalent flow stress sigma_0 average over bending strain [0, 0.25] at characteristic folding strain rate.
    let v_ref = 0.5 * cfg.impact_velocity_m_s;
    let char_dim = match cfg.geometry {
        CrashTubeGeometry::SquareBox { side_c_m, .. } => side_c_m,
        CrashTubeGeometry::Circular { diameter_m, .. } => diameter_m,
    };
    let eps_dot_fold = (0.33 * v_ref / char_dim.max(1e-4)).max(1.0);
    let sigma_0_static =
        0.5 * (cfg.material.a_pa + cfg.material.flow_stress(0.25, cfg.material.eps_dot_0, cfg.material.t_ref_k));

    let static_mean_force_n = match cfg.geometry {
        CrashTubeGeometry::SquareBox { side_c_m, thickness_m, .. } => {
            abramowicz_jones_square_mean_force(sigma_0_static, side_c_m, thickness_m)
        }
        CrashTubeGeometry::Circular { diameter_m, thickness_m, .. } => {
            circular_tube_mean_force(sigma_0_static, diameter_m, thickness_m)
        }
    };

    // Instantaneous progressive folding force including rate enhancement, initial trigger peak,
    // periodic hinge-folding ripple, and exponential densification rise past 75% stroke.
    let force_at = |x: f64, v: f64| -> f64 {
        let rate_est = (0.33 * v.abs() / char_dim.max(1e-4)).max(cfg.material.eps_dot_0);
        let rate_mult = 1.0 + cfg.material.c * (rate_est / cfg.material.eps_dot_0).ln();
        let w = cfg.fold_wavelength_m.max(1e-3);
        let peak_bump = (cfg.trigger_peak_ratio - 1.0).max(0.0) * (-x / (0.35 * w)).exp();
        let fold_ripple = 0.14 * (2.0 * PI * x / w).cos() * (1.0 - (-x / (0.4 * w)).exp());
        let lockup = if x > max_fold_stroke { 8.0 * ((x - max_fold_stroke) / (0.10 * tube_len)).powi(2) } else { 0.0 };
        static_mean_force_n * rate_mult * (1.0 + peak_bump + fold_ripple + lockup).max(0.1)
    };

    let ke0 = 0.5 * cfg.sled_mass_kg * cfg.impact_velocity_m_s * cfg.impact_velocity_m_s;
    let mut time_s = Vec::new();
    let mut crush_stroke_m = Vec::new();
    let mut velocity_m_s = Vec::new();
    let mut crush_force_n = Vec::new();
    let mut deceleration_g = Vec::new();

    let mut t = 0.0_f64;
    let mut x = 0.0_f64;
    let mut v = cfg.impact_velocity_m_s;
    let mut absorbed = 0.0_f64;

    let max_steps = 200_000;
    for _ in 0..max_steps {
        let f_cur = force_at(x, v);
        time_s.push(t);
        crush_stroke_m.push(x);
        velocity_m_s.push(v);
        crush_force_n.push(f_cur);
        deceleration_g.push(f_cur / (cfg.sled_mass_kg * 9.80665));

        if v <= 1e-6 || x >= 0.92 * tube_len {
            break;
        }
        let a_cur = -f_cur / cfg.sled_mass_kg;
        // Exact sub-step clamping when crossing v = 0 cleanly preserves work-energy identity.
        let mut dt = dt_s;
        let v_est = v + a_cur * dt;
        if v_est < 0.0 {
            dt = (-v / a_cur).min(dt_s);
        }
        let x_pred = x + v * dt + 0.5 * a_cur * dt * dt;
        let v_pred = (v + a_cur * dt).max(0.0);
        let f_next = force_at(x_pred, v_pred);
        let a_next = -f_next / cfg.sled_mass_kg;
        let a_avg = 0.5 * (a_cur + a_next);
        let v_vv = if v + a_avg * dt <= 0.0 {
            dt = (-v / a_avg).max(0.0);
            0.0
        } else {
            v + a_avg * dt
        };
        let dx_vv = 0.5 * (v + v_vv) * dt;
        let work_step = 0.5 * (f_cur + f_next) * dx_vv;

        absorbed += work_step;
        x += dx_vv;
        v = v_vv;
        t += dt;
        let _ = eps_dot_fold;
    }

    let final_ke_j = 0.5 * cfg.sled_mass_kg * v * v;
    let peak_force_n = crush_force_n.iter().copied().fold(0.0_f64, f64::max);
    let max_stroke = *crush_stroke_m.last().unwrap_or(&0.0);
    let dynamic_mean_force_n = absorbed / max_stroke.max(1e-9);
    let mass_tube = cfg.material.rho_kg_m3 * cfg.geometry.cross_section_area() * tube_len;
    let mass_crushed = (mass_tube * (max_stroke / tube_len)).max(1e-9);
    let sea_j_per_kg = absorbed / mass_crushed;
    let energy_balance_rel_err = ((absorbed + final_ke_j) - ke0).abs() / ke0.max(1e-12);

    Ok(CrushSimulationResult {
        time_s,
        crush_stroke_m,
        velocity_m_s,
        crush_force_n,
        deceleration_g,
        static_mean_force_n,
        dynamic_mean_force_n,
        peak_force_n,
        peak_to_mean_ratio: peak_force_n / dynamic_mean_force_n.max(1.0),
        max_crush_stroke_m: max_stroke,
        stroke_efficiency: max_stroke / tube_len.max(1e-6),
        sea_j_per_kg,
        initial_ke_j: ke0,
        final_ke_j,
        absorbed_energy_j: absorbed,
        energy_balance_rel_err,
    })
}
