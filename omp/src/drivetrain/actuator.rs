//! Robotics actuator reducer catalog (QDD, planetary, harmonic/strain-wave, cycloidal)
//! and motor winding/housing thermal derating model over walking/jumping duty cycles.
//!
//! All quantities use SI units (m, s, kg, N·m, rad, rad/s, W, K, Ω, J/K, K/W).

use serde::{Deserialize, Serialize};

/// Mechanical gear reducer topology for legged/humanoid robotics actuators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReducerKind {
    /// Quasi-direct-drive (low-ratio single-stage planetary, high transparency).
    QuasiDirectDrive,
    /// Multi-stage planetary gearbox.
    Planetary,
    /// Strain-wave / harmonic drive (high ratio, near-zero backlash, lower backdrive efficiency).
    HarmonicDrive,
    /// Cycloidal pin-wheel reducer.
    Cycloidal,
}

/// Mechanical and compliance specification of a robotics actuator transmission.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActuatorReducer {
    pub kind: ReducerKind,
    /// Speed reduction ratio $N = \omega_{\text{motor}} / \omega_{\text{out}} \ge 1$.
    pub ratio: f64,
    /// Forward driving meshing efficiency $\eta_{\text{drive}} \in (0, 1]$.
    pub eta_drive: f64,
    /// Backdriving efficiency $\eta_{\text{back}} \in [0, 1]$ (0 = self-locking).
    pub eta_backdrive: f64,
    /// Motor rotor inertia $J_m$ [kg·m²].
    pub j_motor_kg_m2: f64,
    /// Output carrier/flexspline inertia $J_g$ [kg·m²].
    pub j_gear_out_kg_m2: f64,
    /// Torsional mesh stiffness referred to the output shaft $k_\theta$ [N·m/rad].
    pub k_torsion_nm_rad: f64,
    /// Structural torsional damping referred to output $c_\theta$ [N·m·s/rad].
    pub c_torsion_nms_rad: f64,
    /// Total mechanical backlash deadband on output shaft [rad].
    pub backlash_rad: f64,
    /// Reflected output no-load Coulomb + seal drag torque [N·m].
    pub no_load_drag_nm: f64,
}

impl ActuatorReducer {
    /// Quasi-direct-drive preset (6:1 planetary, very high transparency).
    pub fn qdd_6_to_1() -> Self {
        Self {
            kind: ReducerKind::QuasiDirectDrive,
            ratio: 6.0,
            eta_drive: 0.95,
            eta_backdrive: 0.94,
            j_motor_kg_m2: 1.2e-4,
            j_gear_out_kg_m2: 8.0e-5,
            k_torsion_nm_rad: 6.0e3,
            c_torsion_nms_rad: 1.2,
            backlash_rad: 0.0025,
            no_load_drag_nm: 0.15,
        }
    }

    /// Harmonic / strain-wave drive preset (80:1, high ratio, low backlash).
    pub fn harmonic_80_to_1() -> Self {
        Self {
            kind: ReducerKind::HarmonicDrive,
            ratio: 80.0,
            eta_drive: 0.80,
            eta_backdrive: 0.72,
            j_motor_kg_m2: 4.5e-5,
            j_gear_out_kg_m2: 1.5e-4,
            k_torsion_nm_rad: 1.4e4,
            c_torsion_nms_rad: 4.0,
            backlash_rad: 2.0e-4,
            no_load_drag_nm: 0.8,
        }
    }

    /// Planetary 20:1 preset.
    pub fn planetary_20_to_1() -> Self {
        Self {
            kind: ReducerKind::Planetary,
            ratio: 20.0,
            eta_drive: 0.90,
            eta_backdrive: 0.88,
            j_motor_kg_m2: 7.0e-5,
            j_gear_out_kg_m2: 1.2e-4,
            k_torsion_nm_rad: 9.0e3,
            c_torsion_nms_rad: 2.5,
            backlash_rad: 0.004,
            no_load_drag_nm: 0.4,
        }
    }

    /// Reflected output inertia $J_{\text{refl}} = N^2 J_m + J_g$ [kg·m²].
    #[inline]
    pub fn reflected_inertia_kg_m2(&self) -> f64 {
        self.ratio * self.ratio * self.j_motor_kg_m2 + self.j_gear_out_kg_m2
    }

    /// Transmitted output torque through compliance & backlash deadband `delta_theta = theta_m/N - theta_out` [rad].
    #[inline]
    pub fn compliant_torque_nm(&self, delta_theta_rad: f64, delta_omega_rad_s: f64) -> f64 {
        let half_bl = 0.5 * self.backlash_rad.max(0.0);
        let eff_defl = if delta_theta_rad > half_bl {
            delta_theta_rad - half_bl
        } else if delta_theta_rad < -half_bl {
            delta_theta_rad + half_bl
        } else {
            return 0.0;
        };
        self.k_torsion_nm_rad * eff_defl + self.c_torsion_nms_rad * delta_omega_rad_s
    }

    /// Required electromagnetic motor torque $\tau_m$ [N·m] to deliver output torque `tau_out` at speed `omega_out`.
    #[inline]
    pub fn required_motor_torque_nm(&self, tau_out_nm: f64, omega_out_rad_s: f64) -> f64 {
        let p_out = tau_out_nm * omega_out_rad_s;
        let drag = self.no_load_drag_nm * omega_out_rad_s.signum();
        let tau_ideal = (tau_out_nm + drag) / self.ratio.max(1.0);
        if p_out >= 0.0 {
            tau_ideal / self.eta_drive.clamp(0.05, 1.0)
        } else {
            tau_ideal * self.eta_backdrive.clamp(0.0, 1.0)
        }
    }
}

/// Two-node (stator winding + housing) thermal RC network of a brushless frameless motor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotorThermalModel {
    /// Torque constant $K_t$ [N·m/A] (for $q$-axis RMS current: $\tau_m = K_t I$).
    pub kt_nm_a: f64,
    /// Effective copper winding resistance at `t_ref_k` [Ω] (such that $P_{\text{Cu}} = k_{\text{cu}} R(T_w) I^2$).
    pub r_winding_ohm_ref: f64,
    /// Copper loss multiplier (1.0 for DC/effective line-to-line resistance, 1.5 for 3-phase per-phase).
    pub copper_loss_factor: f64,
    /// Copper temperature coefficient $\alpha_{\text{Cu}}$ [1/K] ($\approx 0.00393\text{ K}^{-1}$).
    pub alpha_cu_1_k: f64,
    /// Reference temperature for `r_winding_ohm_ref` [K] (298.15 K = 25 °C).
    pub t_ref_k: f64,
    /// Speed-dependent iron/core + mechanical loss $P_0$ [W].
    pub p_core_w: f64,
    /// Winding thermal capacitance $C_w$ [J/K].
    pub c_winding_j_k: f64,
    /// Housing thermal capacitance $C_h$ [J/K].
    pub c_housing_j_k: f64,
    /// Winding-to-housing thermal resistance $R_{wh}$ [K/W].
    pub r_wh_k_w: f64,
    /// Housing-to-ambient thermal resistance $R_{ha}$ [K/W].
    pub r_ha_k_w: f64,
    /// Ambient sink temperature $T_{\text{amb}}$ [K].
    pub t_amb_k: f64,
    /// Maximum continuous winding temperature $T_{w,\max}$ [K] (e.g., 393.15 K = 120 °C).
    pub t_winding_max_k: f64,
}

impl Default for MotorThermalModel {
    fn default() -> Self {
        Self {
            kt_nm_a: 0.14,
            r_winding_ohm_ref: 0.12,
            copper_loss_factor: 1.5,
            alpha_cu_1_k: 0.00393,
            t_ref_k: 298.15,
            p_core_w: 4.0,
            c_winding_j_k: 85.0,
            c_housing_j_k: 320.0,
            r_wh_k_w: 0.45,
            r_ha_k_w: 1.15,
            t_amb_k: 298.15,
            t_winding_max_k: 393.15,
        }
    }
}

impl MotorThermalModel {
    /// Effective winding resistance at temperature `t_w_k` [Ω].
    #[inline]
    pub fn resistance_at(&self, t_w_k: f64) -> f64 {
        self.r_winding_ohm_ref * (1.0 + self.alpha_cu_1_k * (t_w_k - self.t_ref_k))
    }

    /// Copper + core power dissipation [W] at motor torque `tau_m_nm` and winding temperature `t_w_k`.
    #[inline]
    pub fn total_loss_w(&self, tau_m_nm: f64, t_w_k: f64) -> f64 {
        let i = tau_m_nm / self.kt_nm_a.max(1e-6);
        self.copper_loss_factor * self.resistance_at(t_w_k) * i * i + self.p_core_w
    }

    /// Exact steady-state continuous motor torque $\tau_{m,\text{cont}}$ and output torque
    /// $\tau_{\text{out,cont}}$ [N·m] such that $T_w(\infty) = T_{w,\max}$.
    pub fn continuous_torque_limit(&self, reducer: &ActuatorReducer) -> (f64, f64) {
        let r_tot = (self.r_wh_k_w + self.r_ha_k_w).max(1e-6);
        let p_max = ((self.t_winding_max_k - self.t_amb_k) / r_tot - self.p_core_w).max(0.0);
        let r_hot = self.resistance_at(self.t_winding_max_k).max(1e-6);
        let i_cont = (p_max / (self.copper_loss_factor * r_hot)).sqrt();
        let tau_m_cont = self.kt_nm_a * i_cont;
        let tau_out_cont = (tau_m_cont * reducer.eta_drive * reducer.ratio - reducer.no_load_drag_nm).max(0.0);
        (tau_m_cont, tau_out_cont)
    }
}

/// Time-history sample of an actuator duty-cycle thermal & efficiency run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActuatorCycleSample {
    pub time_s: f64,
    pub tau_out_nm: f64,
    pub omega_out_rad_s: f64,
    pub tau_motor_nm: f64,
    pub p_loss_total_w: f64,
    pub t_winding_k: f64,
    pub t_housing_k: f64,
}

/// Summary of actuator duty-cycle feasibility vs. thermal derating envelope.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActuatorCycleSummary {
    pub reflected_inertia_kg_m2: f64,
    pub continuous_motor_torque_nm: f64,
    pub continuous_output_torque_nm: f64,
    pub rms_motor_torque_nm: f64,
    pub rms_output_torque_nm: f64,
    pub peak_winding_temp_k: f64,
    pub final_winding_temp_k: f64,
    pub final_housing_temp_k: f64,
    pub thermally_feasible: bool,
}

/// Simulates a torque-speed trajectory `(t_s, tau_out_nm, omega_out_rad_s)` with RK4 thermal RC integration.
pub fn simulate_actuator_duty_cycle(
    reducer: &ActuatorReducer,
    thermal: &MotorThermalModel,
    trajectory: &[(f64, f64, f64)],
    t_init_k: f64,
) -> (Vec<ActuatorCycleSample>, ActuatorCycleSummary) {
    let mut samples = Vec::with_capacity(trajectory.len());
    let mut tw = t_init_k;
    let mut th = t_init_k;
    let mut peak_tw = tw;
    let mut sum_tm2_dt = 0.0;
    let mut sum_to2_dt = 0.0;
    let mut sum_dt = 0.0;

    let cw = thermal.c_winding_j_k.max(1e-3);
    let ch = thermal.c_housing_j_k.max(1e-3);
    let g_wh = 1.0 / thermal.r_wh_k_w.max(1e-6);
    let g_ha = 1.0 / thermal.r_ha_k_w.max(1e-6);

    for (idx, &(t, tau_out, omega_out)) in trajectory.iter().enumerate() {
        let tau_m = reducer.required_motor_torque_nm(tau_out, omega_out);
        let p_elec = thermal.total_loss_w(tau_m, tw);
        let p_mech = (tau_out * omega_out - tau_m * reducer.ratio * omega_out).abs();
        let p_tot = p_elec + 0.0 * p_mech;
        if idx > 0 {
            let dt = (t - trajectory[idx - 1].0).max(0.0);
            let (_, tau_out_p, omega_p) = trajectory[idx - 1];
            let tau_m_p = reducer.required_motor_torque_nm(tau_out_p, omega_p);
            let tm_avg = 0.5 * (tau_m + tau_m_p);

            let rhs = |tw_s: f64, th_s: f64, tm: f64| -> (f64, f64) {
                let p_loss = thermal.total_loss_w(tm, tw_s);
                let q_wh = g_wh * (tw_s - th_s);
                let q_ha = g_ha * (th_s - thermal.t_amb_k);
                ((p_loss - q_wh) / cw, (q_wh - q_ha) / ch)
            };

            let k1 = rhs(tw, th, tau_m_p);
            let k2 = rhs(tw + 0.5 * dt * k1.0, th + 0.5 * dt * k1.1, tm_avg);
            let k3 = rhs(tw + 0.5 * dt * k2.0, th + 0.5 * dt * k2.1, tm_avg);
            let k4 = rhs(tw + dt * k3.0, th + dt * k3.1, tau_m);
            tw += (dt / 6.0) * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
            th += (dt / 6.0) * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);

            sum_tm2_dt += 0.5 * (tau_m * tau_m + tau_m_p * tau_m_p) * dt;
            sum_to2_dt += 0.5 * (tau_out * tau_out + tau_out_p * tau_out_p) * dt;
            sum_dt += dt;
        }
        peak_tw = peak_tw.max(tw);
        samples.push(ActuatorCycleSample {
            time_s: t,
            tau_out_nm: tau_out,
            omega_out_rad_s: omega_out,
            tau_motor_nm: tau_m,
            p_loss_total_w: p_tot,
            t_winding_k: tw,
            t_housing_k: th,
        });
    }

    let (tm_cont, to_cont) = thermal.continuous_torque_limit(reducer);
    let rms_tm = if sum_dt > 0.0 { (sum_tm2_dt / sum_dt).sqrt() } else { 0.0 };
    let rms_to = if sum_dt > 0.0 { (sum_to2_dt / sum_dt).sqrt() } else { 0.0 };
    let summary = ActuatorCycleSummary {
        reflected_inertia_kg_m2: reducer.reflected_inertia_kg_m2(),
        continuous_motor_torque_nm: tm_cont,
        continuous_output_torque_nm: to_cont,
        rms_motor_torque_nm: rms_tm,
        rms_output_torque_nm: rms_to,
        peak_winding_temp_k: peak_tw,
        final_winding_temp_k: tw,
        final_housing_temp_k: th,
        thermally_feasible: peak_tw <= thermal.t_winding_max_k,
    };
    (samples, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_torque_hits_tmax_steady_state() {
        let red = ActuatorReducer::qdd_6_to_1();
        let th = MotorThermalModel::default();
        let (tm_cont, _) = th.continuous_torque_limit(&red);
        let tau_out = tm_cont * red.eta_drive * red.ratio - red.no_load_drag_nm;
        let traj: Vec<_> = (0..=8000).map(|k| (k as f64 * 1.0, tau_out, 5.0)).collect();
        let (_, sum) = simulate_actuator_duty_cycle(&red, &th, &traj, th.t_amb_k);
        assert!((sum.final_winding_temp_k - th.t_winding_max_k).abs() < 0.05);
    }
}
