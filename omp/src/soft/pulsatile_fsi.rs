//! Pulsatile arterial hemodynamics (3-element Windkessel + Womersley oscillatory flow)
//! coupled to compliant arterial wall / Nitinol-stented segment radial FSI.
//!
//! References:
//! - Womersley, J. R., "Method for the calculation of velocity, rate of flow and viscous drag
//!   in arteries when the pressure gradient is known", J. Physiol. 127(3), 553-563 (1955).
//! - Westerhof, N., Lankhaar, J. W. & Westerhof, B. E., "The arterial Windkessel",
//!   Med. Biol. Eng. Comput. 47, 131-141 (2009).

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::acoustics1d::special::bessel_f;
use crate::soft::nitinol::NitinolStent;

/// 3-element Windkessel (RCR) systemic arterial load parameters.
#[derive(Debug, Clone, Copy)]
pub struct WindkesselParams {
    /// Characteristic aortic/proximal impedance `R_c` (Pa*s/m^3).
    pub r_char_pa_s_m3: f64,
    /// Peripheral systemic vascular resistance `R_p` (Pa*s/m^3).
    pub r_periph_pa_s_m3: f64,
    /// Total arterial compliance `C_art` (m^3/Pa).
    pub c_art_m3_pa: f64,
    /// Venous/outflow reference pressure `P_v` (Pa, ~667 Pa = 5 mmHg).
    pub p_venous_pa: f64,
    /// Cardiac cycle period `T` (s, e.g. 0.857 s for 70 bpm).
    pub cycle_period_s: f64,
    /// Systolic ejection duration `T_sys` (s, ~0.30 s).
    pub systole_duration_s: f64,
    /// Mean cardiac output flow rate (m^3/s, ~8.33e-5 m^3/s = 5 L/min or regional segment flow).
    pub mean_flow_m3_s: f64,
}

impl Default for WindkesselParams {
    /// Human carotid/femoral-scale pulsatile vascular segment parameters.
    fn default() -> Self {
        Self {
            r_char_pa_s_m3: 8.5e7,
            r_periph_pa_s_m3: 1.5e9,
            c_art_m3_pa: 1.2e-9,
            p_venous_pa: 667.0,
            cycle_period_s: 0.857,
            systole_duration_s: 0.30,
            mean_flow_m3_s: 8.33e-6, // ~500 mL/min regional arterial segment
        }
    }
}

impl WindkesselParams {
    /// Half-sine physiological systolic inflow pulse scaled to achieve `mean_flow_m3_s` over `cycle_period_s`.
    pub fn inflow_waveform(&self, t_s: f64) -> f64 {
        let tau = t_s.rem_euclid(self.cycle_period_s);
        if tau <= self.systole_duration_s {
            let q_peak = self.mean_flow_m3_s * PI * self.cycle_period_s / (2.0 * self.systole_duration_s);
            q_peak * (PI * tau / self.systole_duration_s).sin()
        } else {
            0.0
        }
    }
}

/// Complex Womersley transfer response for harmonic order `n >= 0`.
#[derive(Debug, Clone, Copy)]
pub struct WomersleyHarmonic {
    pub womersley_alpha: f64,
    pub flow_phasor_m3_s: Complex64,
    pub wss_phasor_pa: Complex64,
    /// Ratio `|Q_wom| / Q_poiseuille` (`-> 1.0` as `alpha -> 0`).
    pub amplitude_ratio_to_poiseuille: f64,
    /// Phase lag of flow relative to pressure gradient (rad).
    pub phase_lag_rad: f64,
}

/// Evaluates exact Womersley oscillatory flow phasor `Q_n`, wall shear stress phasor `tau_w_n`,
/// and velocity profile ratio for circular tube of radius `r_m`, angular frequency `omega_rad_s`,
/// fluid density `rho`, dynamic viscosity `mu`, and axial pressure gradient phasor `grad_p_pa_m` (`-dp/dz`).
///
/// Reuses `crate::acoustics1d::special::bessel_f(z) = 2 * J1(z) / (z * J0(z))`.
pub fn womersley_harmonic(
    r_m: f64,
    omega_rad_s: f64,
    rho_kg_m3: f64,
    mu_pa_s: f64,
    grad_p_pa_m: Complex64,
) -> WomersleyHarmonic {
    let q_poiseuille = PI * r_m.powi(4) / (8.0 * mu_pa_s) * grad_p_pa_m;
    let tau_poiseuille = 0.5 * r_m * grad_p_pa_m;
    let nu = mu_pa_s / rho_kg_m3;
    let alpha = r_m * (omega_rad_s.abs() / nu).sqrt();

    if alpha < 1e-4 {
        return WomersleyHarmonic {
            womersley_alpha: alpha,
            flow_phasor_m3_s: q_poiseuille,
            wss_phasor_pa: tau_poiseuille,
            amplitude_ratio_to_poiseuille: 1.0,
            phase_lag_rad: 0.0,
        };
    }

    // z = alpha * (-1 + i)/sqrt(2) or alpha * (1 - i)/sqrt(2), both satisfy z^2 = -i * alpha^2.
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let z = Complex64::new(alpha * inv_sqrt2, -alpha * inv_sqrt2);
    let f_z = bessel_f(z);
    let i_omega_rho = Complex64::new(0.0, omega_rad_s * rho_kg_m3);

    let flow_phasor = PI * r_m * r_m * grad_p_pa_m / i_omega_rho * (Complex64::new(1.0, 0.0) - f_z);
    // Exact relation: tau_w = (R / 2) * (-dp/dz) * bessel_f(z) -> (R/2)*grad_p as alpha -> 0.
    let wss_phasor = 0.5 * r_m * grad_p_pa_m * f_z;

    let amp_ratio = flow_phasor.norm() / q_poiseuille.norm().max(1e-30);
    let phase_lag = (grad_p_pa_m / flow_phasor).arg();

    WomersleyHarmonic {
        womersley_alpha: alpha,
        flow_phasor_m3_s: flow_phasor,
        wss_phasor_pa: wss_phasor,
        amplitude_ratio_to_poiseuille: amp_ratio,
        phase_lag_rad: phase_lag,
    }
}

/// Evaluates radial axial-velocity phasor `u(r / R)` normalized or physical (m/s) for Womersley flow.
pub fn womersley_velocity_at_r(
    r_frac: f64,
    r_m: f64,
    omega_rad_s: f64,
    rho_kg_m3: f64,
    mu_pa_s: f64,
    grad_p_pa_m: Complex64,
) -> Complex64 {
    let nu = mu_pa_s / rho_kg_m3;
    let alpha = r_m * (omega_rad_s.abs() / nu).sqrt();
    if alpha < 1e-4 {
        return grad_p_pa_m * (r_m * r_m / (4.0 * mu_pa_s)) * (1.0 - r_frac * r_frac);
    }
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let z = Complex64::new(alpha * inv_sqrt2, -alpha * inv_sqrt2);
    let j0_z = bessel_j0_complex(z);
    let j0_zr = bessel_j0_complex(z * r_frac);
    let i_omega_rho = Complex64::new(0.0, omega_rad_s * rho_kg_m3);
    grad_p_pa_m / i_omega_rho * (Complex64::new(1.0, 0.0) - j0_zr / j0_z)
}

fn bessel_j0_complex(z: Complex64) -> Complex64 {
    if z.norm() <= 18.0 {
        let neg_z2_4 = -0.25 * z * z;
        let mut term = Complex64::new(1.0, 0.0);
        let mut sum = term;
        for k in 1..=50 {
            let kf = k as f64;
            term *= neg_z2_4 / (kf * kf);
            sum += term;
            if term.norm() < 1e-16 * sum.norm().max(1.0) {
                break;
            }
        }
        sum
    } else {
        // Large-|z| principal asymptotic formula for complex z in fourth quadrant
        let inv_2pi_z = (Complex64::new(2.0 / PI, 0.0) / z).sqrt();
        let arg = z - Complex64::new(0.25 * PI, 0.0);
        inv_2pi_z * arg.cos()
    }
}

/// Compliant arterial segment coupled to Windkessel pressure load and optional deployed Nitinol stent.
#[derive(Debug, Clone)]
pub struct ArterialSegmentFsi {
    pub windkessel: WindkesselParams,
    /// Unloaded healthy arterial inner diameter `D_0` (m).
    pub vessel_rest_diameter_m: f64,
    /// Segment length (m).
    pub segment_length_m: f64,
    /// Arterial wall thickness (m).
    pub wall_thickness_m: f64,
    /// Effective incremental arterial circumferential Young's modulus (Pa).
    pub wall_modulus_pa: f64,
    /// Blood density (kg/m^3, ~1060).
    pub blood_rho_kg_m3: f64,
    /// Blood dynamic viscosity (Pa*s, ~0.0035).
    pub blood_mu_pa_s: f64,
    /// Optional deployed self-expanding Nitinol stent inside the segment.
    pub stent: Option<NitinolStent>,
    /// Crimping diameter used prior to deployment (m).
    pub stent_crimp_diameter_m: f64,
}

impl Default for ArterialSegmentFsi {
    fn default() -> Self {
        Self {
            windkessel: WindkesselParams::default(),
            vessel_rest_diameter_m: 0.0062, // 6.2 mm vessel receiving an 8 mm oversized stent
            segment_length_m: 0.025,
            wall_thickness_m: 0.00075,
            wall_modulus_pa: 4.5e5,
            blood_rho_kg_m3: 1060.0,
            blood_mu_pa_s: 0.0035,
            stent: Some(NitinolStent::default()),
            stent_crimp_diameter_m: 0.0022,
        }
    }
}

/// Full cardiac-cycle coupled FSI & Womersley hemodynamic summary.
#[derive(Debug, Clone)]
pub struct FsiCycleResult {
    pub time_s: Vec<f64>,
    pub pressure_pa: Vec<f64>,
    pub lumen_diameter_m: Vec<f64>,
    pub flow_m3_s: Vec<f64>,
    pub wall_shear_stress_pa: Vec<f64>,
    pub systolic_pressure_mmhg: f64,
    pub diastolic_pressure_mmhg: f64,
    pub mean_lumen_diameter_mm: f64,
    pub pulsatile_radial_strain_pct: f64,
    pub fundamental_womersley_alpha: f64,
    pub time_averaged_wss_pa: f64,
    /// Oscillatory Shear Index `OSI = 0.5 * (1 - |int tau_w dt| / int |tau_w| dt)`.
    pub oscillatory_shear_index: f64,
}

impl ArterialSegmentFsi {
    /// Solves equilibrium lumen diameter `D(P)` balancing Laplace arterial wall hoop tension
    /// `sigma_theta * h / R = E * h * (D - D0) / (0.5 * D0 * D)` against transmural blood pressure `P`
    /// plus chronic outward pressure `P_COF(D)` of any deployed Nitinol stent.
    pub fn equilibrium_diameter(&self, blood_pressure_pa: f64) -> Result<f64, String> {
        let (d_min, d_max) = match &self.stent {
            Some(st) => (self.stent_crimp_diameter_m * 1.01, st.nominal_diameter_m * 1.25),
            None => (self.vessel_rest_diameter_m * 0.8, self.vessel_rest_diameter_m * 1.5),
        };
        // Wall restoring pressure P_wall(D) = E_wall * t / (0.5 * D0) * ((D - D0)/D0) * (D0 / D)
        // = 2 * E_wall * t * (D - D0) / (D0 * D)
        let wall_p = |d: f64| -> f64 {
            2.0 * self.wall_modulus_pa * self.wall_thickness_m * (d - self.vessel_rest_diameter_m)
                / (self.vessel_rest_diameter_m * d.max(1e-5))
        };
        let cof_p = |d: f64| -> Result<f64, String> {
            if let Some(st) = &self.stent {
                if d < st.nominal_diameter_m {
                    Ok(st.chronic_outward_pressure(self.stent_crimp_diameter_m, d)?.1)
                } else {
                    Ok(0.0)
                }
            } else {
                Ok(0.0)
            }
        };

        let mut lo = d_min;
        let mut hi = d_max;
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let res = wall_p(mid) - blood_pressure_pa - cof_p(mid)?;
            if res > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
            if (hi - lo).abs() < 1e-9 {
                return Ok(0.5 * (lo + hi));
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Simulates periodic Windkessel blood pressure over `n_cycles`, then solves harmonic Womersley
    /// velocity/WSS on the mean deployed lumen radius and arterial radial FSI wall oscillation.
    pub fn simulate_cardiac_cycle(&self, n_cycles: usize, n_samples: usize) -> Result<FsiCycleResult, String> {
        let n_cyc = n_cycles.max(4);
        let ns = n_samples.max(32);
        let t_cyc = self.windkessel.cycle_period_s;
        let dt = t_cyc / ns as f64;

        // Integrate Windkessel ODE to periodic steady state using RK4.
        let mut p_wk = self.windkessel.p_venous_pa
            + self.windkessel.mean_flow_m3_s * self.windkessel.r_periph_pa_s_m3;
        let dp_wk = |t: f64, p: f64| -> f64 {
            let q = self.windkessel.inflow_waveform(t);
            (q - (p - self.windkessel.p_venous_pa) / self.windkessel.r_periph_pa_s_m3)
                / self.windkessel.c_art_m3_pa
        };

        for cyc in 0..(n_cyc - 1) {
            for i in 0..ns {
                let t = cyc as f64 * t_cyc + i as f64 * dt;
                let k1 = dp_wk(t, p_wk);
                let k2 = dp_wk(t + 0.5 * dt, p_wk + 0.5 * dt * k1);
                let k3 = dp_wk(t + 0.5 * dt, p_wk + 0.5 * dt * k2);
                let k4 = dp_wk(t + dt, p_wk + dt * k3);
                p_wk += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            }
        }

        let mut time_s = Vec::with_capacity(ns);
        let mut pressure_pa = Vec::with_capacity(ns);
        let mut flow_in = Vec::with_capacity(ns);
        let mut lumen_diameter_m = Vec::with_capacity(ns);

        for i in 0..ns {
            let t = i as f64 * dt;
            let q = self.windkessel.inflow_waveform(t);
            let p_art = p_wk + self.windkessel.r_char_pa_s_m3 * q;
            time_s.push(t);
            pressure_pa.push(p_art);
            flow_in.push(q);
            lumen_diameter_m.push(self.equilibrium_diameter(p_art)?);

            let k1 = dp_wk(t, p_wk);
            let k2 = dp_wk(t + 0.5 * dt, p_wk + 0.5 * dt * k1);
            let k3 = dp_wk(t + 0.5 * dt, p_wk + 0.5 * dt * k2);
            let k4 = dp_wk(t + dt, p_wk + dt * k3);
            p_wk += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        }

        // Mean lumen radius for harmonic Womersley decomposition of flow waveform -> exact WSS(t).
        let mean_d = lumen_diameter_m.iter().sum::<f64>() / ns as f64;
        let r_mean = 0.5 * mean_d;
        let omega1 = 2.0 * PI / t_cyc;
        let nu = self.blood_mu_pa_s / self.blood_rho_kg_m3;
        let alpha1 = r_mean * (omega1 / nu).sqrt();

        // Real DFT of flow_in into harmonics k = 0..=8: Q(t) = Re sum Q_k exp(i k omega1 t)
        let max_harm = 8.min(ns / 2 - 1);
        let mut wss_waveform = vec![0.0_f64; ns];

        // k = 0 steady Poiseuille component: tau_w0 = 4 * mu * Q_0 / (pi * R^3)
        let q0 = flow_in.iter().sum::<f64>() / ns as f64;
        let tau_w0 = 4.0 * self.blood_mu_pa_s * q0 / (PI * r_mean.powi(3));
        for w in &mut wss_waveform {
            *w += tau_w0;
        }

        // Harmonics k >= 1: invert Womersley Q_k = (pi R^2 G_k / (i k w rho)) * (1 - F_k) to get G_k, then tau_wk = 0.5*R*G_k*F_k
        for k in 1..=max_harm {
            let mut sum_c = Complex64::new(0.0, 0.0);
            for (n_idx, &qn) in flow_in.iter().enumerate() {
                let ang = -2.0 * PI * (k * n_idx) as f64 / ns as f64;
                sum_c += qn * Complex64::new(ang.cos(), ang.sin());
            }
            // Factor 2 for one-sided cosine/sine reconstruction Re(Q_k exp(i k omega t))
            let qk = 2.0 * sum_c / ns as f64;
            let wom_unit = womersley_harmonic(
                r_mean,
                k as f64 * omega1,
                self.blood_rho_kg_m3,
                self.blood_mu_pa_s,
                Complex64::new(1.0, 0.0),
            );
            let gk = qk / wom_unit.flow_phasor_m3_s;
            let tau_wk = gk * wom_unit.wss_phasor_pa;
            for (n_idx, w) in wss_waveform.iter_mut().enumerate() {
                let ang = 2.0 * PI * (k * n_idx) as f64 / ns as f64;
                *w += (tau_wk * Complex64::new(ang.cos(), ang.sin())).re;
            }
        }

        let p_max = pressure_pa.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p_min = pressure_pa.iter().copied().fold(f64::INFINITY, f64::min);
        let d_max = lumen_diameter_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let d_min = lumen_diameter_m.iter().copied().fold(f64::INFINITY, f64::min);

        let sum_tau = wss_waveform.iter().sum::<f64>();
        let sum_abs_tau = wss_waveform.iter().map(|&t| t.abs()).sum::<f64>();
        let tawss = sum_abs_tau / ns as f64;
        let osi = if sum_abs_tau > 1e-18 {
            0.5 * (1.0 - sum_tau.abs() / sum_abs_tau)
        } else {
            0.0
        };

        Ok(FsiCycleResult {
            time_s,
            pressure_pa,
            lumen_diameter_m,
            flow_m3_s: flow_in,
            wall_shear_stress_pa: wss_waveform,
            systolic_pressure_mmhg: p_max / 133.322368,
            diastolic_pressure_mmhg: p_min / 133.322368,
            mean_lumen_diameter_mm: mean_d * 1e3,
            pulsatile_radial_strain_pct: 100.0 * (d_max - d_min) / d_min.max(1e-9),
            fundamental_womersley_alpha: alpha1,
            time_averaged_wss_pa: tawss,
            oscillatory_shear_index: osi,
        })
    }
}
