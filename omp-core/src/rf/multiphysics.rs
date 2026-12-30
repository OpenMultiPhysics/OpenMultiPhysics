//! Bidirectional high-frequency electromagnetic multiphysics couplings in SI units under the
//! $e^{+j\omega t}$ phasor convention:
//!
//! 1. **Two-Way Coupled 1D/2D Microwave Dielectric Heating**
//!    ([`solve_microwave_heating_1d`], [`solve_microwave_heating_2d`]):
//!    stratified 1D exact transfer-matrix (generalized reflection recurrence, overflow-free) and
//!    2D $\text{TE}_{10}$ waveguide Q4 Helmholtz FEM coupled to transient implicit heat conduction
//!    with Robin convection, Stefan–Boltzmann radiation, temperature-dependent permittivity/loss
//!    (e.g., Kaatze 1989 water, Debye muscle, or linear `TempLaw`), optional closed-loop PID
//!    power control, and exact discrete energy conservation accounting.
//! 2. **RF ↔ Thermal ↔ Structural Cavity Detuning**
//!    ([`solve_rf_thermal_structural_detuning`]):
//!    3D metallic cavity eigenmode and Slater (1946) perturbation via [`super::fem3d`], driven
//!    by self-consistent Lorentzian wall dissipation $P_{\text{wall}}(T, \Delta f)$, implicit
//!    lumped thermal wall dynamics, $\sigma(T)$ skin-depth $Q_0(T)$ drift, CTE expansion, and
//!    optional closed-loop PI mechanical/piezo frequency tuning.
//! 3. **RF ↔ Electrical Circuit Harmonic Matching & Network Coupling**
//!    ([`solve_rf_circuit_harmonic`], [`solve_rf_circuit_harmonic_zin`],
//!    [`design_l_section_match`]):
//!    1-port and 2-port complex $S(f)$ or $Z_{\text{in}}(f)$ coupled to a Thevenin source
//!    $(V_s, Z_s)$ through an arbitrary L-section, $\Pi$, T, or cascaded RLC matching ladder,
//!    reporting matched impedance, return loss, VSWR, transducer power gain, and power split.
//! 4. **RF ↔ Electrical Circuit Live Transient Co-Simulation**
//!    ([`solve_rf_circuit_transient_tline`], [`solve_rf_circuit_transient_fdtd`]):
//!    - Transmission line (`BergeronLine` exact Norton companion) coupled to an active RF source
//!      and a nonlinear Schottky diode + parallel RC rectifier/envelope-detector load solved via
//!      exact scalar-reduced damped Newton–Raphson at every step.
//!    - 3D Yee FDTD grid (`Fdtd3dGrid::run_with_circuit_trait`) coupled via [`RlcCircuitPort`]
//!      implementing [`CircuitPortStep`] for a real lumped source + series/parallel RLC circuit.
//!
//! # References
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 2–6 & 12.
//! - J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9.
//! - U. Kaatze, "Complex permittivity of water as a function of frequency and temperature",
//!   *J. Chem. Eng. Data* 34(4):371–374, 1989.
//! - J. C. Slater, "Microwave electronics", *Rev. Mod. Phys.* 18(4):441–512, 1946.
//! - H. W. Dommel, "Digital computer solution of electromagnetic transients in single- and
//!   multiphase networks", *IEEE Trans. Power Appar. Syst.* PAS-88(4):388–399, 1969.
//! - M. Piket-May, A. Taflove & J. Baron, "FD-TD modeling of digital signal propagation in 3-D
//!   circuits with passive and active loads", *IEEE Trans. Microw. Theory Tech.* 42(8):1454–1462,
//!   1994.
//! - A. Taflove & S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain
//!   Method*, 3rd ed., Artech House, 2005, Ch. 3 & 15.

use super::fdtd::{
    CircuitPort, CircuitPortStep, Fdtd3dConfig, Fdtd3dGrid, FdtdAxis, FdtdBoundaries, FdtdMaterial,
    LumpedPort, Waveform,
};
use super::fem3d::{
    CavityDeformation, CavityOptions, FACE_CYL_BOTTOM, FACE_CYL_TOP, FACE_CYL_WALL,
    FACE_SPHERE_SHELL, FACE_X_MAX, FACE_X_MIN, FACE_Y_MAX, FACE_Y_MIN, FACE_Z_MAX, FACE_Z_MIN,
    RfTetMesh, slater_cavity_detuning, solve_cavity_eigenmodes,
};
use super::materials::{C0, EPS0, ETA0, MU0, RfMaterial};
use super::network::NPortMatrix;
use super::tline::BergeronLine;
use crate::exec::{ParSparseLu, ParSymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::MatMut;
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Stefan–Boltzmann constant $\sigma_{\text{SB}}$ [W/(m²·K⁴)] (exact SI 2019 definition).
const SIGMA_SB: f64 = 5.670_374_419e-8;
/// Default $2 \times 2$ Gauss quadrature point $\pm 1/\sqrt{3}$.
const SQRT_3_INV: f64 = 0.577_350_269_189_625_8;

// =================================================================================================
// 1. Two-Way Coupled 1D / 2D Microwave Dielectric Heating
// =================================================================================================

/// Back-wall electromagnetic termination for the 1D dielectric slab solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlabBacking {
    /// Semi-infinite free space ($\eta_{\text{back}} = \eta_0$); transmits power $|T|^2$.
    Air,
    /// Perfect electric conductor ($E(L) = 0$, $\rho = -1$, zero transmission).
    Pec,
    /// Semi-infinite medium matched to the last slab layer ($\rho = 0$, zero back reflection).
    Matched,
}

/// Optional closed-loop PID controller regulating incident RF power $P_{\text{in}}(t)$ [W]
/// to track a target peak temperature `t_setpoint_k` [K].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PidControlConfig {
    pub enabled: bool,
    pub t_setpoint_k: f64,
    /// Proportional gain [W/K].
    pub kp: f64,
    /// Integral gain [W/(K·s)].
    pub ki: f64,
    /// Derivative gain [W·s/K] (applied on measurement to avoid setpoint kick).
    pub kd: f64,
    /// Minimum actuator power clamp [W].
    pub p_min_w: f64,
    /// Maximum actuator power clamp [W].
    pub p_max_w: f64,
}

impl Default for PidControlConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            t_setpoint_k: 333.15,
            kp: 50.0,
            ki: 1.0,
            kd: 0.0,
            p_min_w: 0.0,
            p_max_w: 1000.0,
        }
    }
}

/// Configuration for [`solve_microwave_heating_1d`] and [`solve_microwave_heating_2d`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicrowaveHeatingConfig {
    /// RF carrier frequency $f$ [Hz].
    pub freq_hz: f64,
    /// Domain length $L$ [m] along wave propagation direction $x$ (slab thickness in 1D;
    /// waveguide length in 2D).
    pub slab_length_m: f64,
    /// Illuminated beam cross-sectional area $A$ [m²] (1D solver; $P_{\text{in}} = I_0 A$).
    pub area_m2: f64,
    /// Constant CW incident RF power $P_{\text{in}}$ [W] when `pid.enabled == false`.
    pub incident_power_w: f64,
    /// Temperature-dependent dielectric material (e.g., `RfMaterial::distilled_water()`).
    pub material: RfMaterial,
    /// Back-face EM boundary condition (`Air`, `Pec`, or `Matched`).
    pub backing: SlabBacking,
    /// Number of finite-volume cells along propagation direction $x$.
    pub n_x: usize,
    /// Number of finite-volume cells along waveguide width $y$ (2D solver only).
    pub n_y: usize,
    /// Rectangular waveguide broad-wall width $a$ [m] along $y$ (2D solver; default WR-340).
    pub waveguide_height_m: f64,
    /// Rectangular waveguide narrow-wall height $b$ [m] along $z$ (2D solver; default WR-340).
    pub waveguide_depth_m: f64,
    /// Normalized start/end bounds of the dielectric load inside the 2D waveguide $[0, 1]^2$.
    pub load_x_start_frac: f64,
    pub load_x_end_frac: f64,
    pub load_y_start_frac: f64,
    pub load_y_end_frac: f64,
    /// Initial uniform dielectric temperature [K].
    pub t_init_k: f64,
    /// Ambient fluid/radiation sink temperature $T_\infty$ [K].
    pub t_ambient_k: f64,
    /// Left-boundary Robin convective heat-transfer coefficient $h_L$ [W/(m²·K)].
    pub h_left_w_m2_k: f64,
    /// Right-boundary Robin convective heat-transfer coefficient $h_R$ [W/(m²·K)].
    pub h_right_w_m2_k: f64,
    /// Left-boundary surface emissivity $\varepsilon_L \in [0, 1]$ for Stefan–Boltzmann radiation.
    pub emissivity_left: f64,
    /// Right-boundary surface emissivity $\varepsilon_R \in [0, 1]$ for Stefan–Boltzmann radiation.
    pub emissivity_right: f64,
    /// Total thermal simulation duration [s].
    pub t_end_s: f64,
    /// Thermal macro-step size $\Delta t$ [s].
    pub dt_s: f64,
    /// Optional closed-loop PID temperature controller regulating `p_in_w`.
    pub pid: PidControlConfig,
    /// Optional fixed Dirichlet temperature [K] at $x = 0$ (overrides Robin + radiation).
    pub dirichlet_left_k: Option<f64>,
    /// Optional fixed Dirichlet temperature [K] at $x = L$ (overrides Robin + radiation).
    pub dirichlet_right_k: Option<f64>,
}

impl Default for MicrowaveHeatingConfig {
    fn default() -> Self {
        Self {
            freq_hz: 2.45e9,
            slab_length_m: 0.04,
            area_m2: 0.01,
            incident_power_w: 250.0,
            material: RfMaterial::distilled_water(),
            backing: SlabBacking::Air,
            n_x: 40,
            n_y: 12,
            waveguide_height_m: 0.08636, // WR-340 broad wall a [m]
            waveguide_depth_m: 0.04318,  // WR-340 narrow wall b [m]
            load_x_start_frac: 0.30,
            load_x_end_frac: 0.70,
            load_y_start_frac: 0.15,
            load_y_end_frac: 0.85,
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_left_w_m2_k: 10.0,
            h_right_w_m2_k: 10.0,
            emissivity_left: 0.0,
            emissivity_right: 0.0,
            t_end_s: 60.0,
            dt_s: 1.0,
            pid: PidControlConfig::default(),
            dirichlet_left_k: None,
            dirichlet_right_k: None,
        }
    }
}

/// Time-history and final spatial fields returned by [`solve_microwave_heating_1d`] and
/// [`solve_microwave_heating_2d`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicrowaveHeatingResult {
    pub times_s: Vec<f64>,
    pub x_m: Vec<f64>,
    /// Cell-center $y$ coordinates [m] (empty in 1D, length `ny` in 2D).
    pub y_m: Vec<f64>,
    pub t_max_k: Vec<f64>,
    pub t_mean_k: Vec<f64>,
    pub p_in_w: Vec<f64>,
    pub p_abs_w: Vec<f64>,
    pub p_loss_boundary_w: Vec<f64>,
    pub s11_mag: Vec<f64>,
    pub s21_mag: Vec<f64>,
    pub reflection_power_frac: Vec<f64>,
    pub transmission_power_frac: Vec<f64>,
    pub absorption_frac: Vec<f64>,
    /// Cumulative absorbed RF energy $\int_0^{t_{\text{end}}} P_{\text{abs}}\,dt$ [J].
    pub energy_absorbed_j: f64,
    /// Cumulative boundary heat loss $\int_0^{t_{\text{end}}} \dot{Q}_{\text{conv+rad}}\,dt$ [J].
    pub energy_boundary_loss_j: f64,
    /// Change in stored sensible heat $\int_V \rho c_p (T_{\text{end}} - T_0)\,dV$ [J].
    pub energy_stored_delta_j: f64,
    /// Relative discrete energy residual $|E_{\text{abs}} - E_{\text{loss}} - \Delta E_{\text{st}}| / E_{\text{scale}}$.
    pub energy_balance_rel_err: f64,
    /// Final cell-center temperature [K] (`len = nx` in 1D; `nx * ny` row-major `[ix*ny + iy]` in 2D).
    pub final_temp_k: Vec<f64>,
    /// Final cell-averaged volumetric RF heating $Q_{\text{rf}}$ [W/m³].
    pub final_q_rf_w_m3: Vec<f64>,
    /// Final cell RMS-phasor peak electric-field magnitude $|E|$ [V/m].
    pub final_e_mag_v_m: Vec<f64>,
    pub nx: usize,
    pub ny: usize,
}

/// Exact analytical steady-state temperature profile for 1D Beer–Lambert exponential heating:
/// $$-k_{\text{th}} \frac{d^2 T}{dx^2} = q_0 e^{-(2\alpha) x}, \qquad T(0) = T_L,\quad T(L) = T_R.$$
///
/// Uses a Taylor series when $|(2\alpha) L| < 10^{-5}$ to avoid catastrophic cancellation in the
/// uniform-heating limit $2\alpha \to 0$.
pub fn analytic_beer_lambert_steady_temp(
    x: f64,
    l: f64,
    q0: f64,
    two_alpha: f64,
    k_th: f64,
    t_left: f64,
    t_right: f64,
) -> f64 {
    if l <= 0.0 || k_th <= 0.0 {
        return t_left;
    }
    let a = two_alpha;
    let xi = x.clamp(0.0, l);
    let frac = xi / l;
    if (a * l).abs() < 1.0e-5 {
        let double_int = |s: f64| -> f64 {
            let as_ = a * s;
            s * s * (0.5 - as_ / 6.0 + as_ * as_ / 24.0 - as_.powi(3) / 120.0 + as_.powi(4) / 720.0)
        };
        return t_left + (t_right - t_left) * frac + (q0 / k_th) * (frac * double_int(l) - double_int(xi));
    }
    let coeff = q0 / (k_th * a * a);
    let g_x = -coeff * (-a * xi).exp();
    let g_0 = -coeff;
    let g_l = -coeff * (-a * l).exp();
    t_left + (g_x - g_0) + (t_right - t_left - (g_l - g_0)) * frac
}

/// Evaluates $(1 - e^{-u}) / u$ accurately for all $u \ge 0$ including $u \to 0$.
#[inline]
fn expm1_neg_ratio(u: f64) -> f64 {
    if u.abs() < 1.0e-5 {
        1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0
    } else {
        -(-u).exp_m1() / u
    }
}

/// Evaluates $\sin(x) / x$ accurately near $x = 0$.
#[inline]
fn sinc_rad(x: f64) -> f64 {
    if x.abs() < 1.0e-5 {
        1.0 - (x * x) / 6.0 + x.powi(4) / 120.0
    } else {
        x.sin() / x
    }
}

/// Linearized Stefan–Boltzmann radiative heat-transfer coefficient
/// $h_{\text{rad}}(T_s) = \varepsilon \sigma_{\text{SB}} (T_s^2 + T_\infty^2)(T_s + T_\infty)$ [W/(m²·K)].
#[inline]
fn rad_coeff(emissivity: f64, t_surf_k: f64, t_amb_k: f64) -> f64 {
    let eps = emissivity.clamp(0.0, 1.0);
    if eps <= 0.0 {
        return 0.0;
    }
    let ts = t_surf_k.max(1.0);
    let ta = t_amb_k.max(1.0);
    eps * SIGMA_SB * (ts * ts + ta * ta) * (ts + ta)
}

/// Solves a strictly diagonally dominant tridiagonal system $l_i x_{i-1} + d_i x_i + u_i x_{i+1} = b_i$.
fn solve_tridiag(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
    c_buf: &mut [f64],
    d_buf: &mut [f64],
    x_out: &mut [f64],
) -> Result<(), String> {
    let n = diag.len();
    if n == 0 {
        return Err("empty tridiagonal system".into());
    }
    if n == 1 {
        if diag[0].abs() < 1.0e-30 {
            return Err("singular 1x1 tridiagonal system".into());
        }
        x_out[0] = rhs[0] / diag[0];
        return Ok(());
    }
    if diag[0].abs() < 1.0e-30 {
        return Err("singular tridiagonal system at row 0".into());
    }
    c_buf[0] = upper[0] / diag[0];
    d_buf[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_buf[i - 1];
        if denom.abs() < 1.0e-30 {
            return Err(format!("singular tridiagonal system at row {i}"));
        }
        c_buf[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d_buf[i] = (rhs[i] - lower[i] * d_buf[i - 1]) / denom;
    }
    x_out[n - 1] = d_buf[n - 1];
    for i in (0..(n - 1)).rev() {
        x_out[i] = d_buf[i] - c_buf[i] * x_out[i + 1];
    }
    Ok(())
}

/// Stateful anti-windup PID power controller (derivative on measurement).
struct PidState {
    integral: f64,
    prev_pv: f64,
    initialized: bool,
}

impl PidState {
    fn new(initial_pv: f64) -> Self {
        Self {
            integral: 0.0,
            prev_pv: initial_pv,
            initialized: false,
        }
    }

    fn update(&mut self, cfg: &PidControlConfig, pv: f64, dt_s: f64) -> f64 {
        let err = cfg.t_setpoint_k - pv;
        let deriv = if self.initialized && dt_s > 0.0 {
            -(pv - self.prev_pv) / dt_s
        } else {
            0.0
        };
        let p_term = cfg.kp * err;
        let d_term = cfg.kd * deriv;
        let u_unsat = p_term + cfg.ki * (self.integral + err * dt_s) + d_term;
        let p_min = cfg.p_min_w.max(0.0);
        let p_max = cfg.p_max_w.max(p_min);
        let u_sat = u_unsat.clamp(p_min, p_max);
        // Conditional integration anti-windup: only integrate when unsaturated or unwinding.
        let pushing_high = u_unsat > p_max && err > 0.0;
        let pushing_low = u_unsat < p_min && err < 0.0;
        if !(pushing_high || pushing_low) && cfg.ki != 0.0 {
            self.integral += err * dt_s;
        }
        self.prev_pv = pv;
        self.initialized = true;
        u_sat
    }
}

/// Validates shared heating configuration fields.
fn validate_heating_common(cfg: &MicrowaveHeatingConfig) -> Result<(), String> {
    if !(cfg.freq_hz.is_finite() && cfg.freq_hz > 0.0) {
        return Err("MicrowaveHeatingConfig requires freq_hz > 0".into());
    }
    if !(cfg.slab_length_m.is_finite() && cfg.slab_length_m > 0.0) {
        return Err("MicrowaveHeatingConfig requires slab_length_m > 0".into());
    }
    if !(cfg.incident_power_w.is_finite() && cfg.incident_power_w >= 0.0) {
        return Err("MicrowaveHeatingConfig requires incident_power_w >= 0".into());
    }
    if !(cfg.t_init_k.is_finite() && cfg.t_init_k > 0.0 && cfg.t_ambient_k.is_finite() && cfg.t_ambient_k > 0.0) {
        return Err("MicrowaveHeatingConfig requires positive temperatures [K]".into());
    }
    if !(cfg.t_end_s.is_finite() && cfg.t_end_s > 0.0 && cfg.dt_s.is_finite() && cfg.dt_s > 0.0) {
        return Err("MicrowaveHeatingConfig requires t_end_s > 0 and dt_s > 0".into());
    }
    if !(cfg.material.rho_kg_m3 > 0.0 && cfg.material.cp_j_kg_k > 0.0 && cfg.material.k_th_w_m_k > 0.0) {
        return Err("MicrowaveHeatingConfig material requires positive rho, cp, and k_th".into());
    }
    if cfg.h_left_w_m2_k < 0.0 || cfg.h_right_w_m2_k < 0.0 {
        return Err("convection coefficients must be non-negative".into());
    }
    Ok(())
}

/// One exact stratified 1D EM solve on `temps_k` returning `(R, T, r_frac, t_frac, a_frac, q_rf, e_mag)`.
///
/// Uses overflow-free generalized reflection recurrence anchored at local layer faces so every
/// exponential factor satisfies $|e^{-j k_i \Delta x}| \le 1$, and computes exact analytically
/// integrated cell averages $\overline{|E|^2}$ and $\overline{|H|^2}$ so Poynting's power balance
/// closes to machine precision for arbitrary loss and cell count.
fn solve_1d_em_stratified(
    freq_hz: f64,
    dx: f64,
    p_in_w: f64,
    area_m2: f64,
    mat: &RfMaterial,
    backing: SlabBacking,
    temps_k: &[f64],
    q_rf_out: &mut [f64],
    e_mag_out: &mut [f64],
) -> (C64, C64, f64, f64, f64, f64) {
    let n = temps_k.len();
    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let eta0 = C64::new(ETA0, 0.0);
    let mu_r = mat.mu_r_eff(freq_hz);
    let i_inc = p_in_w / area_m2;
    let e_inc = (2.0 * ETA0 * i_inc.max(0.0)).sqrt();

    let mut eps_list = Vec::with_capacity(n);
    let mut k_list = Vec::with_capacity(n);
    let mut eta_list = Vec::with_capacity(n);
    let mut p_list = Vec::with_capacity(n);

    for &t in temps_k {
        let er = mat.eps_r_eff(freq_hz, t);
        let mut k = C64::new(k0, 0.0) * (er * mu_r).sqrt();
        // Passive forward decay e^{-jkx}: Im(k) <= 0 under e^{+jwt}.
        if k.im > 0.0 || (k.im == 0.0 && k.re < 0.0) {
            k = -k;
        }
        let mut eta = eta0 * (mu_r / er).sqrt();
        if eta.re < 0.0 || (eta.re == 0.0 && eta.im < 0.0) {
            eta = -eta;
        }
        let p = (C64::new(0.0, -1.0) * k * dx).exp();
        eps_list.push(er);
        k_list.push(k);
        eta_list.push(eta);
        p_list.push(p);
    }

    // Backward recurrence for reflection coefficient rho_i = b_i / (a_i * p_i) at right face of cell i.
    let mut rho = vec![C64::new(0.0, 0.0); n];
    let mut gamma_left = vec![C64::new(0.0, 0.0); n];
    rho[n - 1] = match backing {
        SlabBacking::Air => (eta0 - eta_list[n - 1]) / (eta0 + eta_list[n - 1]),
        SlabBacking::Pec => C64::new(-1.0, 0.0),
        SlabBacking::Matched => C64::new(0.0, 0.0),
    };
    gamma_left[n - 1] = rho[n - 1] * p_list[n - 1] * p_list[n - 1];
    for i in (0..(n - 1)).rev() {
        let r_ij = (eta_list[i + 1] - eta_list[i]) / (eta_list[i + 1] + eta_list[i]);
        let g_next = gamma_left[i + 1];
        rho[i] = (r_ij + g_next) / (C64::new(1.0, 0.0) + r_ij * g_next);
        gamma_left[i] = rho[i] * p_list[i] * p_list[i];
    }

    let r_0 = (eta_list[0] - eta0) / (eta_list[0] + eta0);
    let r_total = (r_0 + gamma_left[0]) / (C64::new(1.0, 0.0) + r_0 * gamma_left[0]);

    // Forward amplitude sweep with zero exponential overflow.
    // Track both physical amplitude (scaled by e_inc) and unit-incident factor for S21 even if P_in = 0.
    let mut a_prev_unit = C64::new(1.0, 0.0);
    let mut eta_prev = eta0;
    let mut p_abs_area = 0.0_f64;

    for i in 0..n {
        let r_ij = (eta_list[i] - eta_prev) / (eta_list[i] + eta_prev);
        let t_ij = C64::new(1.0, 0.0) + r_ij;
        let a_unit = a_prev_unit * (t_ij / (C64::new(1.0, 0.0) + r_ij * gamma_left[i]));
        let a_i = a_unit * e_inc;
        let b_i = rho[i] * p_list[i] * a_i;
        a_prev_unit = a_unit * p_list[i];
        eta_prev = eta_list[i];

        // Exact cell-averaged |E|^2 and |H|^2 over xi in [0, dx].
        // With E(xi) = a e^{-j k xi} + b e^{+j k (xi - dx)}, the phase factors in the cross-term
        // exponential and integral cancel identically, leaving exp(-alpha*dx) * sinc(beta*dx).
        let alpha = (-k_list[i].im).max(0.0);
        let beta = k_list[i].re;
        let f_self = expm1_neg_ratio(2.0 * alpha * dx);
        let f_cross = (-alpha * dx).exp() * sinc_rad(beta * dx);
        let cross_term = 2.0 * (a_i * b_i.conj()).re * f_cross;
        let self_term = (a_i.norm_sqr() + b_i.norm_sqr()) * f_self;
        let e2_avg = (self_term + cross_term).max(0.0);
        let h2_avg = ((self_term - cross_term) / eta_list[i].norm_sqr().max(1.0e-30)).max(0.0);

        let eps_dp = (-eps_list[i].im).max(0.0);
        let mu_dp = (-mu_r.im).max(0.0);
        let qe = 0.5 * omega * EPS0 * eps_dp * e2_avg;
        let qm = 0.5 * omega * MU0 * mu_dp * h2_avg;
        let qt = qe + qm;
        q_rf_out[i] = qt;
        e_mag_out[i] = e2_avg.sqrt();
        p_abs_area += qt * dx;
    }

    let (t_total, i_trans) = match backing {
        SlabBacking::Air => {
            let t = a_prev_unit * (C64::new(1.0, 0.0) + rho[n - 1]);
            let e_t = t * e_inc;
            (t, 0.5 * e_t.norm_sqr() / ETA0)
        }
        SlabBacking::Pec => (C64::new(0.0, 0.0), 0.0),
        SlabBacking::Matched => {
            let t = a_prev_unit;
            let e_t = t * e_inc;
            let it = 0.5 * e_t.norm_sqr() * (C64::new(1.0, 0.0) / eta_list[n - 1].conj()).re.max(0.0);
            (t, it)
        }
    };

    let p_abs_w = p_abs_area * area_m2;
    let r_frac = r_total.norm_sqr().clamp(0.0, 1.0);
    let t_frac = if i_inc > 0.0 { (i_trans / i_inc).clamp(0.0, 1.0) } else { 0.0 };
    let a_frac = if p_in_w > 0.0 { (p_abs_w / p_in_w).clamp(0.0, 1.0) } else { 0.0 };
    (r_total, t_total, r_frac, t_frac, a_frac, p_abs_w)
}

/// Computes effective heat-transfer conductance $U_{\text{eff}}$ [W/(m²·K)] combining half-cell
/// conduction resistance $\Delta s / (2 k_{\text{th}})$ in series with Robin convection plus
/// linearized Stefan–Boltzmann radiation (evaluated at self-consistent surface temperature $T_s$).
fn effective_boundary_u(
    ds: f64,
    k_th: f64,
    h_conv: f64,
    emissivity: f64,
    t_cell: f64,
    t_amb: f64,
    dirichlet: Option<f64>,
) -> (f64, f64) {
    if let Some(t_bc) = dirichlet {
        return (2.0 * k_th / ds, t_bc);
    }
    let r_cond = 0.5 * ds / k_th;
    let mut t_surf = t_cell;
    let mut h_eff = h_conv + rad_coeff(emissivity, t_surf, t_amb);
    // 3 safeguarded Picard iterations converge surface radiation temperature accurately.
    for _ in 0..3 {
        let u = 1.0 / (r_cond + 1.0 / h_eff.max(1.0e-30));
        if h_eff <= 0.0 {
            return (0.0, t_amb);
        }
        t_surf = t_cell - (u / h_eff) * (t_cell - t_amb);
        h_eff = h_conv + rad_coeff(emissivity, t_surf, t_amb);
    }
    if h_eff <= 0.0 {
        (0.0, t_amb)
    } else {
        (1.0 / (r_cond + 1.0 / h_eff), t_amb)
    }
}

/// Solves two-way coupled 1D electromagnetic wave propagation and transient heat conduction
/// through a temperature-dependent lossy dielectric slab $x \in [0, L]$ with optional PID
/// temperature regulation.
pub fn solve_microwave_heating_1d(cfg: &MicrowaveHeatingConfig) -> Result<MicrowaveHeatingResult, String> {
    validate_heating_common(cfg)?;
    if !(cfg.area_m2.is_finite() && cfg.area_m2 > 0.0) {
        return Err("solve_microwave_heating_1d requires area_m2 > 0".into());
    }
    let nx = cfg.n_x.max(1);
    let dx = cfg.slab_length_m / nx as f64;
    let n_steps = (cfg.t_end_s / cfg.dt_s).ceil().max(1.0) as usize;
    let dt = cfg.t_end_s / n_steps as f64;
    let rho = cfg.material.rho_kg_m3;
    let cp = cfg.material.cp_j_kg_k;
    let k_th = cfg.material.k_th_w_m_k;
    let vol_cell = dx * cfg.area_m2;
    let c_cell = rho * cp * vol_cell;
    let g_int = k_th * cfg.area_m2 / dx;

    let x_m: Vec<f64> = (0..nx).map(|i| (i as f64 + 0.5) * dx).collect();
    let mut temp = vec![cfg.t_init_k; nx];
    let mut temp_next = vec![cfg.t_init_k; nx];
    let mut q_rf = vec![0.0_f64; nx];
    let mut e_mag = vec![0.0_f64; nx];

    let mut lower = vec![0.0_f64; nx];
    let mut diag = vec![0.0_f64; nx];
    let mut upper = vec![0.0_f64; nx];
    let mut rhs = vec![0.0_f64; nx];
    let mut c_buf = vec![0.0_f64; nx];
    let mut d_buf = vec![0.0_f64; nx];

    let mut pid = PidState::new(cfg.t_init_k);

    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut t_max_k = Vec::with_capacity(n_steps + 1);
    let mut t_mean_k = Vec::with_capacity(n_steps + 1);
    let mut p_in_hist = Vec::with_capacity(n_steps + 1);
    let mut p_abs_hist = Vec::with_capacity(n_steps + 1);
    let mut p_loss_hist = Vec::with_capacity(n_steps + 1);
    let mut s11_mag = Vec::with_capacity(n_steps + 1);
    let mut s21_mag = Vec::with_capacity(n_steps + 1);
    let mut refl_frac = Vec::with_capacity(n_steps + 1);
    let mut trans_frac = Vec::with_capacity(n_steps + 1);
    let mut abs_frac = Vec::with_capacity(n_steps + 1);

    let mut e_abs_total = 0.0_f64;
    let mut e_loss_total = 0.0_f64;

    // Initial EM state at t = 0.
    let p0 = if cfg.pid.enabled {
        pid.update(&cfg.pid, cfg.t_init_k, dt)
    } else {
        cfg.incident_power_w
    };
    let (r0, t0, rf0, tf0, af0, p_abs0) = solve_1d_em_stratified(
        cfg.freq_hz,
        dx,
        p0,
        cfg.area_m2,
        &cfg.material,
        cfg.backing,
        &temp,
        &mut q_rf,
        &mut e_mag,
    );
    let (u_l0, tl0) = effective_boundary_u(
        dx,
        k_th,
        cfg.h_left_w_m2_k,
        cfg.emissivity_left,
        temp[0],
        cfg.t_ambient_k,
        cfg.dirichlet_left_k,
    );
    let (u_r0, tr0) = effective_boundary_u(
        dx,
        k_th,
        cfg.h_right_w_m2_k,
        cfg.emissivity_right,
        temp[nx - 1],
        cfg.t_ambient_k,
        cfg.dirichlet_right_k,
    );
    let p_loss0 = (u_l0 * (temp[0] - tl0) + u_r0 * (temp[nx - 1] - tr0)) * cfg.area_m2;

    times_s.push(0.0);
    t_max_k.push(cfg.t_init_k);
    t_mean_k.push(cfg.t_init_k);
    p_in_hist.push(p0);
    p_abs_hist.push(p_abs0);
    p_loss_hist.push(p_loss0);
    s11_mag.push(r0.norm());
    s21_mag.push(t0.norm());
    refl_frac.push(rf0);
    trans_frac.push(tf0);
    abs_frac.push(af0);

    for step in 1..=n_steps {
        let t_now = step as f64 * dt;
        let t_peak_prev = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p_in = if cfg.pid.enabled {
            pid.update(&cfg.pid, t_peak_prev, dt)
        } else {
            cfg.incident_power_w
        };

        // EM solve at start of step temperature profile (2-way coupled macro-stepping).
        let (r_coef, t_coef, r_f, t_f, a_f, p_abs) = solve_1d_em_stratified(
            cfg.freq_hz,
            dx,
            p_in,
            cfg.area_m2,
            &cfg.material,
            cfg.backing,
            &temp,
            &mut q_rf,
            &mut e_mag,
        );

        // Linearized Robin + radiation boundary conductance, refreshed once after trial solve
        // so both the linear system and recorded boundary loss use identical coefficients.
        let mut u_l = 0.0_f64;
        let mut tl = cfg.t_ambient_k;
        let mut u_r = 0.0_f64;
        let mut tr = cfg.t_ambient_k;
        let mut t_est_l = temp[0];
        let mut t_est_r = temp[nx - 1];

        for _ in 0..2 {
            let bl = effective_boundary_u(
                dx,
                k_th,
                cfg.h_left_w_m2_k,
                cfg.emissivity_left,
                t_est_l,
                cfg.t_ambient_k,
                cfg.dirichlet_left_k,
            );
            let br = effective_boundary_u(
                dx,
                k_th,
                cfg.h_right_w_m2_k,
                cfg.emissivity_right,
                t_est_r,
                cfg.t_ambient_k,
                cfg.dirichlet_right_k,
            );
            u_l = bl.0;
            tl = bl.1;
            u_r = br.0;
            tr = br.1;

            let g_l = u_l * cfg.area_m2;
            let g_r = u_r * cfg.area_m2;
            let c_dt = c_cell / dt;

            for i in 0..nx {
                let mut d = c_dt;
                let mut b = c_dt * temp[i] + q_rf[i] * vol_cell;
                if i > 0 {
                    lower[i] = -g_int;
                    d += g_int;
                } else {
                    lower[i] = 0.0;
                    d += g_l;
                    b += g_l * tl;
                }
                if i + 1 < nx {
                    upper[i] = -g_int;
                    d += g_int;
                } else {
                    upper[i] = 0.0;
                    d += g_r;
                    b += g_r * tr;
                }
                diag[i] = d;
                rhs[i] = b;
            }
            solve_tridiag(&lower, &diag, &upper, &rhs, &mut c_buf, &mut d_buf, &mut temp_next)?;
            t_est_l = temp_next[0];
            t_est_r = temp_next[nx - 1];
        }

        let p_loss = (u_l * (temp_next[0] - tl) + u_r * (temp_next[nx - 1] - tr)) * cfg.area_m2;
        e_abs_total += p_abs * dt;
        e_loss_total += p_loss * dt;

        temp.copy_from_slice(&temp_next);
        let t_max = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let t_mean = temp.iter().sum::<f64>() / nx as f64;

        times_s.push(t_now);
        t_max_k.push(t_max);
        t_mean_k.push(t_mean);
        p_in_hist.push(p_in);
        p_abs_hist.push(p_abs);
        p_loss_hist.push(p_loss);
        s11_mag.push(r_coef.norm());
        s21_mag.push(t_coef.norm());
        refl_frac.push(r_f);
        trans_frac.push(t_f);
        abs_frac.push(a_f);
    }

    // Refresh final EM field at final temperature for consistent snapshot outputs.
    let p_final = *p_in_hist.last().unwrap_or(&cfg.incident_power_w);
    let _ = solve_1d_em_stratified(
        cfg.freq_hz,
        dx,
        p_final,
        cfg.area_m2,
        &cfg.material,
        cfg.backing,
        &temp,
        &mut q_rf,
        &mut e_mag,
    );

    let e_stored_delta: f64 = temp.iter().map(|&t| c_cell * (t - cfg.t_init_k)).sum();
    let e_scale = e_abs_total
        .abs()
        .max(e_loss_total.abs())
        .max(e_stored_delta.abs())
        .max(1.0e-12);
    let energy_balance_rel_err = (e_abs_total - e_loss_total - e_stored_delta).abs() / e_scale;

    Ok(MicrowaveHeatingResult {
        times_s,
        x_m,
        y_m: Vec::new(),
        t_max_k,
        t_mean_k,
        p_in_w: p_in_hist,
        p_abs_w: p_abs_hist,
        p_loss_boundary_w: p_loss_hist,
        s11_mag,
        s21_mag,
        reflection_power_frac: refl_frac,
        transmission_power_frac: trans_frac,
        absorption_frac: abs_frac,
        energy_absorbed_j: e_abs_total,
        energy_boundary_loss_j: e_loss_total,
        energy_stored_delta_j: e_stored_delta,
        energy_balance_rel_err,
        final_temp_k: temp,
        final_q_rf_w_m3: q_rf,
        final_e_mag_v_m: e_mag,
        nx,
        ny: 1,
    })
}

/// Evaluates Q4 bilinear shape functions and physical gradients at reference point `(xi, eta)`.
#[inline]
fn q4_shape_and_grad(xi: f64, eta: f64, dx: f64, dy: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let n = [
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ];
    let inv_hx = 2.0 / dx;
    let inv_hy = 2.0 / dy;
    let dn_dx = [
        -0.25 * (1.0 - eta) * inv_hx,
        0.25 * (1.0 - eta) * inv_hx,
        0.25 * (1.0 + eta) * inv_hx,
        -0.25 * (1.0 + eta) * inv_hx,
    ];
    let dn_dy = [
        -0.25 * (1.0 - xi) * inv_hy,
        -0.25 * (1.0 + xi) * inv_hy,
        0.25 * (1.0 + xi) * inv_hy,
        0.25 * (1.0 - xi) * inv_hy,
    ];
    (n, dn_dx, dn_dy)
}

/// Solves two-way coupled 2D $\text{TE}_{10}$ rectangular-waveguide Helmholtz Q4 FEM and
/// transient implicit finite-volume heat conduction over the embedded dielectric load region.
///
/// The waveguide spans $x \in [0, L]$ (propagation) and $y \in [0, a]$ (broad wall, PEC at
/// $y = 0, a$), with depth $b$ along $z$. Mode $\text{TE}_{10}$ requires $f > c_0 / (2a)$.
/// Symbolic sparse LU factorizations for both the EM and thermal systems are computed once and
/// reused across every thermal macro-step.
pub fn solve_microwave_heating_2d(cfg: &MicrowaveHeatingConfig) -> Result<MicrowaveHeatingResult, String> {
    validate_heating_common(cfg)?;
    let nx = cfg.n_x.max(4);
    let ny = cfg.n_y.max(4);
    let lx = cfg.slab_length_m;
    let a = cfg.waveguide_height_m;
    let b = cfg.waveguide_depth_m;
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err("solve_microwave_heating_2d requires positive waveguide_height_m and waveguide_depth_m".into());
    }
    let omega = 2.0 * PI * cfg.freq_hz;
    let k0 = omega / C0;
    let kc10 = PI / a;
    if k0 <= kc10 {
        let fc = C0 / (2.0 * a);
        return Err(format!(
            "frequency {:.3e} Hz is at or below TE10 cutoff {:.3e} Hz for waveguide width {:.4} m",
            cfg.freq_hz, fc, a
        ));
    }
    let beta10 = (k0 * k0 - kc10 * kc10).sqrt();
    let dx = lx / nx as f64;
    let dy = a / ny as f64;
    let jac = 0.25 * dx * dy;

    let ix0 = ((cfg.load_x_start_frac.clamp(0.0, 1.0) * nx as f64).floor() as usize).min(nx - 1);
    let ix1 = ((cfg.load_x_end_frac.clamp(0.0, 1.0) * nx as f64).ceil() as usize).max(ix0 + 1).min(nx);
    let iy0 = ((cfg.load_y_start_frac.clamp(0.0, 1.0) * ny as f64).floor() as usize).min(ny - 1);
    let iy1 = ((cfg.load_y_end_frac.clamp(0.0, 1.0) * ny as f64).ceil() as usize).max(iy0 + 1).min(ny);
    let nlx = ix1 - ix0;
    let nly = iy1 - iy0;
    let n_load = nlx * nly;

    let n_steps = (cfg.t_end_s / cfg.dt_s).ceil().max(1.0) as usize;
    let dt = cfg.t_end_s / n_steps as f64;
    let rho = cfg.material.rho_kg_m3;
    let cp = cfg.material.cp_j_kg_k;
    let k_th = cfg.material.k_th_w_m_k;
    let vol_cell = dx * dy * b;
    let c_cell = rho * cp * vol_cell;
    let g_x_int = k_th * dy * b / dx;
    let g_y_int = k_th * dx * b / dy;

    let is_load_cell = |ix: usize, iy: usize| ix >= ix0 && ix < ix1 && iy >= iy0 && iy < iy1;
    let load_idx = |ix: usize, iy: usize| (ix - ix0) * nly + (iy - iy0);

    // Precompute reference Q4 unit stiffness and mass matrices via exact 2x2 Gauss quadrature.
    let gp = [-SQRT_3_INV, SQRT_3_INV];
    let mut k_ref = [[0.0_f64; 4]; 4];
    let mut m_ref = [[0.0_f64; 4]; 4];
    for &xi in &gp {
        for &eta in &gp {
            let (n, dndx, dndy) = q4_shape_and_grad(xi, eta, dx, dy);
            for i in 0..4 {
                for j in 0..4 {
                    k_ref[i][j] += (dndx[i] * dndx[j] + dndy[i] * dndy[j]) * jac;
                    m_ref[i][j] += n[i] * n[j] * jac;
                }
            }
        }
    }
    // 1D edge mass matrix along y of length dy: [[dy/3, dy/6], [dy/6, dy/3]].
    let em_diag = dy / 3.0;
    let em_off = dy / 6.0;

    // Nodal EM DOF mapping: PEC walls at iy = 0, ny (and x = L when backing == Pec).
    let n_nodes_x = nx + 1;
    let n_nodes_y = ny + 1;
    let node_id = |ix: usize, iy: usize| ix * n_nodes_y + iy;
    let n_nodes = n_nodes_x * n_nodes_y;
    let mut free_map = vec![usize::MAX; n_nodes];
    let mut n_free = 0usize;
    let pec_back = cfg.backing == SlabBacking::Pec;
    for ix in 0..n_nodes_x {
        if pec_back && ix == nx {
            continue;
        }
        for iy in 1..ny {
            free_map[node_id(ix, iy)] = n_free;
            n_free += 1;
        }
    }

    // Build fixed EM triplet pattern once so symbolic LU is reused across every thermal step.
    let mut em_pattern_coords: Vec<(usize, usize)> = Vec::new();
    let elem_nodes = |ix: usize, iy: usize| {
        [
            node_id(ix, iy),
            node_id(ix + 1, iy),
            node_id(ix + 1, iy + 1),
            node_id(ix, iy + 1),
        ]
    };
    for ix in 0..nx {
        for iy in 0..ny {
            let ns = elem_nodes(ix, iy);
            for &ni in &ns {
                let fi = free_map[ni];
                if fi == usize::MAX {
                    continue;
                }
                for &nj in &ns {
                    let fj = free_map[nj];
                    if fj != usize::MAX {
                        em_pattern_coords.push((fi, fj));
                    }
                }
            }
        }
    }
    let port_ix_pair = [0usize, nx];
    let port_ix_slice: &[usize] = if pec_back { &port_ix_pair[..1] } else { &port_ix_pair[..] };
    for iy in 0..ny {
        for &ix_port in port_ix_slice {
            let n0 = node_id(ix_port, iy);
            let n1 = node_id(ix_port, iy + 1);
            for &(ni, nj) in &[(n0, n0), (n0, n1), (n1, n0), (n1, n1)] {
                let fi = free_map[ni];
                let fj = free_map[nj];
                if fi != usize::MAX && fj != usize::MAX {
                    em_pattern_coords.push((fi, fj));
                }
            }
        }
    }
    let dummy_trips: Vec<Triplet<usize, usize, C64>> = em_pattern_coords
        .iter()
        .map(|&(r, c)| Triplet::new(r, c, C64::new(1.0, 0.0)))
        .collect();
    let em_template = SparseColMat::<usize, C64>::try_new_from_triplets(n_free, n_free, &dummy_trips)
        .map_err(|e| format!("2D waveguide EM sparse pattern failed: {e:?}"))?;
    let em_sym_lu = ParSymbolicLu::try_new(em_template.symbolic())
        .map_err(|e| format!("2D waveguide EM symbolic LU failed: {e:?}"))?;

    // Build fixed unit-amplitude RHS vector for TE10 incident wave at x = 0.
    // Exact integral of 2 j beta10 sin(pi y / a) * N_i(y) over each edge [y_k, y_{k+1}].
    let mut rhs_unit = vec![C64::new(0.0, 0.0); n_free];
    for iy in 0..ny {
        let y0 = iy as f64 * dy;
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        // 2-point Gauss quadrature on edge [0, dy] (accurate to O(dy^4)).
        for &xi in &gp {
            let u = 0.5 * (xi + 1.0);
            let y = y0 + u * dy;
            let val = (PI * y / a).sin() * (0.5 * dy);
            s0 += val * (1.0 - u);
            s1 += val * u;
        }
        let f0 = free_map[node_id(0, iy)];
        let f1 = free_map[node_id(0, iy + 1)];
        let scale = C64::new(0.0, 2.0 * beta10);
        if f0 != usize::MAX {
            rhs_unit[f0] += scale * s0;
        }
        if f1 != usize::MAX {
            rhs_unit[f1] += scale * s1;
        }
    }

    // Build thermal symbolic LU pattern once on the n_load dielectric cells.
    let mut th_sym_trips = Vec::with_capacity(5 * n_load);
    for lx_i in 0..nlx {
        for ly_i in 0..nly {
            let id = lx_i * nly + ly_i;
            th_sym_trips.push(Triplet::new(id, id, 1.0_f64));
            if lx_i > 0 {
                th_sym_trips.push(Triplet::new(id, (lx_i - 1) * nly + ly_i, 1.0));
            }
            if lx_i + 1 < nlx {
                th_sym_trips.push(Triplet::new(id, (lx_i + 1) * nly + ly_i, 1.0));
            }
            if ly_i > 0 {
                th_sym_trips.push(Triplet::new(id, lx_i * nly + (ly_i - 1), 1.0));
            }
            if ly_i + 1 < nly {
                th_sym_trips.push(Triplet::new(id, lx_i * nly + (ly_i + 1), 1.0));
            }
        }
    }
    let th_template = SparseColMat::<usize, f64>::try_new_from_triplets(n_load, n_load, &th_sym_trips)
        .map_err(|e| format!("2D thermal sparse pattern failed: {e:?}"))?;
    let th_sym_lu = ParSymbolicLu::try_new(th_template.symbolic())
        .map_err(|e| format!("2D thermal symbolic LU failed: {e:?}"))?;

    let mu_r_load = cfg.material.mu_r_eff(cfg.freq_hz);
    let inv_mu_load = C64::new(1.0, 0.0) / mu_r_load;
    let inv_mu_im = inv_mu_load.im.max(0.0);
    let x_m: Vec<f64> = (0..nx).map(|i| (i as f64 + 0.5) * dx).collect();
    let y_m: Vec<f64> = (0..ny).map(|j| (j as f64 + 0.5) * dy).collect();

    let mut temp_full = vec![cfg.t_ambient_k; nx * ny];
    let mut t_load = vec![cfg.t_init_k; n_load];
    let mut q_rf_full = vec![0.0_f64; nx * ny];
    let mut e_mag_full = vec![0.0_f64; nx * ny];
    for ix in ix0..ix1 {
        for iy in iy0..iy1 {
            temp_full[ix * ny + iy] = cfg.t_init_k;
        }
    }

    let modal_proj = |e_nodes: &[C64], ix_port: usize| -> C64 {
        let mut sum = C64::new(0.0, 0.0);
        for iy in 0..ny {
            let e0 = e_nodes[node_id(ix_port, iy)];
            let e1 = e_nodes[node_id(ix_port, iy + 1)];
            let y0 = iy as f64 * dy;
            for &xi in &gp {
                let u = 0.5 * (xi + 1.0);
                let e_pt = e0 * (1.0 - u) + e1 * u;
                sum += e_pt * (PI * (y0 + u * dy) / a).sin() * (0.5 * dy);
            }
        }
        sum * (2.0 / a)
    };

    let solve_2d_em = |t_load_cur: &[f64],
                       p_in_w: f64,
                       q_out: &mut [f64],
                       emag_out: &mut [f64]|
     -> Result<(C64, C64, f64, f64, f64, f64), String> {
        let e0_amp = (4.0 * omega * MU0 * p_in_w.max(0.0) / (beta10 * a * b)).sqrt();
        let mut trips = Vec::with_capacity(em_pattern_coords.len());
        let k0_sq = k0 * k0;
        let mut elem_eps = vec![C64::new(1.0, 0.0); nx * ny];

        for ix in 0..nx {
            for iy in 0..ny {
                let (inv_mu, er) = if is_load_cell(ix, iy) {
                    (inv_mu_load, cfg.material.eps_r_eff(cfg.freq_hz, t_load_cur[load_idx(ix, iy)]))
                } else {
                    (C64::new(1.0, 0.0), C64::new(1.0, 0.0))
                };
                elem_eps[ix * ny + iy] = er;
                let ns = elem_nodes(ix, iy);
                for (i, &ni) in ns.iter().enumerate() {
                    let fi = free_map[ni];
                    if fi == usize::MAX {
                        continue;
                    }
                    for (j, &nj) in ns.iter().enumerate() {
                        let fj = free_map[nj];
                        if fj != usize::MAX {
                            let val = inv_mu * k_ref[i][j] - er * (k0_sq * m_ref[i][j]);
                            trips.push(Triplet::new(fi, fj, val));
                        }
                    }
                }
            }
        }
        let port_jbeta = C64::new(0.0, beta10);
        for iy in 0..ny {
            for &ix_port in port_ix_slice {
                let n0 = node_id(ix_port, iy);
                let n1 = node_id(ix_port, iy + 1);
                for &(ni, nj, w) in &[
                    (n0, n0, em_diag),
                    (n0, n1, em_off),
                    (n1, n0, em_off),
                    (n1, n1, em_diag),
                ] {
                    let fi = free_map[ni];
                    let fj = free_map[nj];
                    if fi != usize::MAX && fj != usize::MAX {
                        trips.push(Triplet::new(fi, fj, port_jbeta * w));
                    }
                }
            }
        }
        let a_mat = SparseColMat::<usize, C64>::try_new_from_triplets(n_free, n_free, &trips)
            .map_err(|e| format!("2D waveguide EM matrix assembly failed: {e:?}"))?;
        let lu = ParSparseLu::try_new_with_symbolic(em_sym_lu.clone(), a_mat.as_ref())
            .map_err(|e| format!("2D waveguide EM LU solve failed: {e:?}"))?;

        let mut sol = rhs_unit.clone();
        lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut sol, n_free, 1));

        let mut e_nodes = vec![C64::new(0.0, 0.0); n_nodes];
        for id in 0..n_nodes {
            let fi = free_map[id];
            if fi != usize::MAX {
                e_nodes[id] = sol[fi] * e0_amp;
            }
        }

        // Extract modal TE10 S11 and S21 using unit-incident field (even when p_in == 0).
        let mut e_unit = vec![C64::new(0.0, 0.0); n_nodes];
        for id in 0..n_nodes {
            let fi = free_map[id];
            if fi != usize::MAX {
                e_unit[id] = sol[fi];
            }
        }
        let s11 = modal_proj(&e_unit, 0) - C64::new(1.0, 0.0);
        let s21 = if pec_back {
            C64::new(0.0, 0.0)
        } else {
            modal_proj(&e_unit, nx)
        };

        // Exact element-averaged |E_z|^2 and |grad E_z|^2 via 2x2 Gauss quadrature.
        let mut p_abs = 0.0_f64;
        for ix in 0..nx {
            for iy in 0..ny {
                let ns = elem_nodes(ix, iy);
                let ec = [e_nodes[ns[0]], e_nodes[ns[1]], e_nodes[ns[2]], e_nodes[ns[3]]];
                let mut e2_sum = 0.0_f64;
                let mut g2_sum = 0.0_f64;
                for &xi in &gp {
                    for &eta in &gp {
                        let (n, dndx, dndy) = q4_shape_and_grad(xi, eta, dx, dy);
                        let mut ez = C64::new(0.0, 0.0);
                        let mut gx = C64::new(0.0, 0.0);
                        let mut gy = C64::new(0.0, 0.0);
                        for k in 0..4 {
                            ez += ec[k] * n[k];
                            gx += ec[k] * dndx[k];
                            gy += ec[k] * dndy[k];
                        }
                        e2_sum += ez.norm_sqr();
                        g2_sum += gx.norm_sqr() + gy.norm_sqr();
                    }
                }
                let e2_avg = 0.25 * e2_sum;
                let g2_avg = 0.25 * g2_sum;
                let idx_c = ix * ny + iy;
                emag_out[idx_c] = e2_avg.sqrt();
                if is_load_cell(ix, iy) {
                    let eps_dp = (-elem_eps[idx_c].im).max(0.0);
                    let qe = 0.5 * omega * EPS0 * eps_dp * e2_avg;
                    let qm = 0.5 / (omega * MU0) * inv_mu_im * g2_avg;
                    let qt = qe + qm;
                    q_out[idx_c] = qt;
                    p_abs += qt * vol_cell;
                } else {
                    q_out[idx_c] = 0.0;
                }
            }
        }
        let r_frac = s11.norm_sqr().clamp(0.0, 1.0);
        let t_frac = s21.norm_sqr().clamp(0.0, 1.0);
        let a_frac = if p_in_w > 0.0 { (p_abs / p_in_w).clamp(0.0, 1.0) } else { 0.0 };
        Ok((s11, s21, r_frac, t_frac, a_frac, p_abs))
    };

    let h_side = 0.5 * (cfg.h_left_w_m2_k + cfg.h_right_w_m2_k);
    let eps_side = 0.5 * (cfg.emissivity_left + cfg.emissivity_right);

    let mut pid = PidState::new(cfg.t_init_k);
    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut t_max_k = Vec::with_capacity(n_steps + 1);
    let mut t_mean_k = Vec::with_capacity(n_steps + 1);
    let mut p_in_hist = Vec::with_capacity(n_steps + 1);
    let mut p_abs_hist = Vec::with_capacity(n_steps + 1);
    let mut p_loss_hist = Vec::with_capacity(n_steps + 1);
    let mut s11_mag = Vec::with_capacity(n_steps + 1);
    let mut s21_mag = Vec::with_capacity(n_steps + 1);
    let mut refl_frac = Vec::with_capacity(n_steps + 1);
    let mut trans_frac = Vec::with_capacity(n_steps + 1);
    let mut abs_frac = Vec::with_capacity(n_steps + 1);

    let p0 = if cfg.pid.enabled {
        pid.update(&cfg.pid, cfg.t_init_k, dt)
    } else {
        cfg.incident_power_w
    };
    let (s11_0, s21_0, rf0, tf0, af0, p_abs0) = solve_2d_em(&t_load, p0, &mut q_rf_full, &mut e_mag_full)?;
    let (u_l0, tl0) = effective_boundary_u(dx, k_th, cfg.h_left_w_m2_k, cfg.emissivity_left, cfg.t_init_k, cfg.t_ambient_k, cfg.dirichlet_left_k);
    let (u_r0, tr0) = effective_boundary_u(dx, k_th, cfg.h_right_w_m2_k, cfg.emissivity_right, cfg.t_init_k, cfg.t_ambient_k, cfg.dirichlet_right_k);
    let (u_s0, ts0) = effective_boundary_u(dy, k_th, h_side, eps_side, cfg.t_init_k, cfg.t_ambient_k, None);
    let p_loss0 = (nly as f64) * (dy * b) * (u_l0 * (cfg.t_init_k - tl0) + u_r0 * (cfg.t_init_k - tr0))
        + 2.0 * (nlx as f64) * (dx * b) * u_s0 * (cfg.t_init_k - ts0);

    times_s.push(0.0);
    t_max_k.push(cfg.t_init_k);
    t_mean_k.push(cfg.t_init_k);
    p_in_hist.push(p0);
    p_abs_hist.push(p_abs0);
    p_loss_hist.push(p_loss0);
    s11_mag.push(s11_0.norm());
    s21_mag.push(s21_0.norm());
    refl_frac.push(rf0);
    trans_frac.push(tf0);
    abs_frac.push(af0);

    let mut e_abs_total = 0.0_f64;
    let mut e_loss_total = 0.0_f64;
    let c_dt = c_cell / dt;

    for step in 1..=n_steps {
        let t_now = step as f64 * dt;
        let t_peak_prev = t_load.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p_in = if cfg.pid.enabled {
            pid.update(&cfg.pid, t_peak_prev, dt)
        } else {
            cfg.incident_power_w
        };

        let (s11, s21, rf, tf, af, p_abs) = solve_2d_em(&t_load, p_in, &mut q_rf_full, &mut e_mag_full)?;

        // Implicit 2D thermal step with exact matching boundary loss accumulation.
        let mut th_trips = Vec::with_capacity(5 * n_load);
        let mut rhs_th = vec![0.0_f64; n_load];
        let mut bc_terms: Vec<(usize, f64, f64)> = Vec::new();
        for lx_i in 0..nlx {
            let ix = ix0 + lx_i;
            for ly_i in 0..nly {
                let iy = iy0 + ly_i;
                let id = lx_i * nly + ly_i;
                let t_c = t_load[id];
                let mut diag = c_dt;
                let mut b_val = c_dt * t_c + q_rf_full[ix * ny + iy] * vol_cell;

                if lx_i > 0 {
                    th_trips.push(Triplet::new(id, (lx_i - 1) * nly + ly_i, -g_x_int));
                    diag += g_x_int;
                } else {
                    let (u, t_bc) = effective_boundary_u(
                        dx, k_th, cfg.h_left_w_m2_k, cfg.emissivity_left, t_c, cfg.t_ambient_k, cfg.dirichlet_left_k,
                    );
                    let g = u * dy * b;
                    diag += g;
                    b_val += g * t_bc;
                    bc_terms.push((id, g, t_bc));
                }
                if lx_i + 1 < nlx {
                    th_trips.push(Triplet::new(id, (lx_i + 1) * nly + ly_i, -g_x_int));
                    diag += g_x_int;
                } else {
                    let (u, t_bc) = effective_boundary_u(
                        dx, k_th, cfg.h_right_w_m2_k, cfg.emissivity_right, t_c, cfg.t_ambient_k, cfg.dirichlet_right_k,
                    );
                    let g = u * dy * b;
                    diag += g;
                    b_val += g * t_bc;
                    bc_terms.push((id, g, t_bc));
                }
                if ly_i > 0 {
                    th_trips.push(Triplet::new(id, lx_i * nly + (ly_i - 1), -g_y_int));
                    diag += g_y_int;
                } else {
                    let (u, t_bc) = effective_boundary_u(dy, k_th, h_side, eps_side, t_c, cfg.t_ambient_k, None);
                    let g = u * dx * b;
                    diag += g;
                    b_val += g * t_bc;
                    bc_terms.push((id, g, t_bc));
                }
                if ly_i + 1 < nly {
                    th_trips.push(Triplet::new(id, lx_i * nly + (ly_i + 1), -g_y_int));
                    diag += g_y_int;
                } else {
                    let (u, t_bc) = effective_boundary_u(dy, k_th, h_side, eps_side, t_c, cfg.t_ambient_k, None);
                    let g = u * dx * b;
                    diag += g;
                    b_val += g * t_bc;
                    bc_terms.push((id, g, t_bc));
                }
                th_trips.push(Triplet::new(id, id, diag));
                rhs_th[id] = b_val;
            }
        }
        let th_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_load, n_load, &th_trips)
            .map_err(|e| format!("2D thermal assembly failed: {e:?}"))?;
        let th_lu = ParSparseLu::try_new_with_symbolic(th_sym_lu.clone(), th_mat.as_ref())
            .map_err(|e| format!("2D thermal LU solve failed: {e:?}"))?;
        th_lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut rhs_th, n_load, 1));
        t_load.copy_from_slice(&rhs_th);

        let p_loss: f64 = bc_terms.iter().map(|&(id, g, t_bc)| g * (t_load[id] - t_bc)).sum();
        e_abs_total += p_abs * dt;
        e_loss_total += p_loss * dt;

        let t_max = t_load.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let t_mean = t_load.iter().sum::<f64>() / n_load as f64;

        times_s.push(t_now);
        t_max_k.push(t_max);
        t_mean_k.push(t_mean);
        p_in_hist.push(p_in);
        p_abs_hist.push(p_abs);
        p_loss_hist.push(p_loss);
        s11_mag.push(s11.norm());
        s21_mag.push(s21.norm());
        refl_frac.push(rf);
        trans_frac.push(tf);
        abs_frac.push(af);
    }

    let p_final = *p_in_hist.last().unwrap_or(&cfg.incident_power_w);
    let _ = solve_2d_em(&t_load, p_final, &mut q_rf_full, &mut e_mag_full)?;

    for lx_i in 0..nlx {
        for ly_i in 0..nly {
            temp_full[(ix0 + lx_i) * ny + (iy0 + ly_i)] = t_load[lx_i * nly + ly_i];
        }
    }

    let e_stored_delta: f64 = t_load.iter().map(|&t| c_cell * (t - cfg.t_init_k)).sum();
    let e_scale = e_abs_total
        .abs()
        .max(e_loss_total.abs())
        .max(e_stored_delta.abs())
        .max(1.0e-12);
    let energy_balance_rel_err = (e_abs_total - e_loss_total - e_stored_delta).abs() / e_scale;

    Ok(MicrowaveHeatingResult {
        times_s,
        x_m,
        y_m,
        t_max_k,
        t_mean_k,
        p_in_w: p_in_hist,
        p_abs_w: p_abs_hist,
        p_loss_boundary_w: p_loss_hist,
        s11_mag,
        s21_mag,
        reflection_power_frac: refl_frac,
        transmission_power_frac: trans_frac,
        absorption_frac: abs_frac,
        energy_absorbed_j: e_abs_total,
        energy_boundary_loss_j: e_loss_total,
        energy_stored_delta_j: e_stored_delta,
        energy_balance_rel_err,
        final_temp_k: temp_full,
        final_q_rf_w_m3: q_rf_full,
        final_e_mag_v_m: e_mag_full,
        nx,
        ny,
    })
}

// =================================================================================================
// 2. RF <-> Thermal <-> Structural Cavity Detuning
// =================================================================================================

/// 3D metallic cavity geometry parameterized for [`solve_rf_thermal_structural_detuning`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CavityGeometry {
    /// Rectangular box cavity of dimensions $(a, b, d)$ [m].
    Rectangular {
        a_m: f64,
        b_m: f64,
        d_m: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    },
    /// Circular cylindrical cavity of radius `radius_m` and height `height_m` [m].
    Cylindrical {
        radius_m: f64,
        height_m: f64,
        nr: usize,
        ntheta: usize,
        nz: usize,
    },
    /// Spherical cavity of radius `radius_m` [m].
    Spherical {
        radius_m: f64,
        n_subdiv: usize,
        nr: usize,
    },
}

/// Optional closed-loop PI mechanical/piezo frequency tuner compensating thermal detuning.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavityTunerConfig {
    pub enabled: bool,
    /// Proportional frequency-shift gain [Hz / Hz].
    pub kp_hz_per_hz: f64,
    /// Integral frequency-shift gain [Hz / (Hz·s)].
    pub ki_hz_per_hz_s: f64,
    /// Maximum symmetric tuner actuation range $\pm |\delta f_{\max}|$ [Hz].
    pub max_shift_hz: f64,
}

impl Default for CavityTunerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            kp_hz_per_hz: 0.8,
            ki_hz_per_hz_s: 0.2,
            max_shift_hz: 5.0e6,
        }
    }
}

/// Configuration for [`solve_rf_thermal_structural_detuning`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavityDetuningConfig {
    pub geometry: CavityGeometry,
    /// Lossy metallic wall material supplying $\sigma(T)$ and $\alpha_{\text{CTE}}$.
    pub wall_material: RfMaterial,
    /// CW input RF power $P_{\text{in}}$ [W].
    pub p_in_w: f64,
    /// Coupler coupling coefficient $\beta_c = Q_0 / Q_e$ (`1.0` = critically coupled).
    pub beta_c: f64,
    /// Optional fixed RF drive frequency [Hz] (defaults to cold resonant frequency $f_0$).
    pub f_drive_hz: Option<f64>,
    /// Lumped thermal capacitance $C_{\text{th}}$ [J/K] (matches wired `th_mass`).
    pub c_th_j_k: f64,
    /// Lumped thermal conductance to ambient $G_{\text{th}}$ [W/K] (matches wired `th_convection`).
    pub g_th_w_k: f64,
    /// Reference temperature $T_{\text{ref}}$ [K] at which the cold cavity is machined.
    pub temp_ref_k: f64,
    /// Initial cavity wall temperature $T_0$ [K].
    pub temp_init_k: f64,
    /// Ambient sink temperature $T_{\text{amb}}$ [K].
    pub temp_amb_k: f64,
    /// Total transient duration [s].
    pub t_end_s: f64,
    /// Implicit time step $\Delta t$ [s].
    pub dt_s: f64,
    /// Optional closed-loop PI tuner configuration.
    pub tuner: CavityTunerConfig,
}

impl Default for CavityDetuningConfig {
    fn default() -> Self {
        Self {
            geometry: CavityGeometry::Rectangular {
                a_m: 0.04,
                b_m: 0.02,
                d_m: 0.03,
                nx: 4,
                ny: 3,
                nz: 4,
            },
            wall_material: RfMaterial::copper(),
            p_in_w: 500.0,
            beta_c: 1.0,
            f_drive_hz: None,
            c_th_j_k: 400.0,
            g_th_w_k: 8.0,
            temp_ref_k: 293.15,
            temp_init_k: 293.15,
            temp_amb_k: 293.15,
            t_end_s: 300.0,
            dt_s: 2.0,
            tuner: CavityTunerConfig::default(),
        }
    }
}

/// Time-history and sensitivity results returned by [`solve_rf_thermal_structural_detuning`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavityDetuningResult {
    pub times_s: Vec<f64>,
    pub temp_k: Vec<f64>,
    pub freq_hz: Vec<f64>,
    /// Resonance shift relative to drive frequency $f_{\text{res}}(t) - f_{\text{drive}}$ [Hz].
    pub delta_f_hz: Vec<f64>,
    /// Unloaded temperature-dependent wall quality factor $Q_0(T)$.
    pub q_factor: Vec<f64>,
    /// Self-consistent Lorentzian RF power dissipated in cavity walls $P_{\text{wall}}(t)$ [W].
    pub p_wall_w: Vec<f64>,
    /// Reflection coefficient magnitude $|S_{11}|$ [dB].
    pub s11_db: Vec<f64>,
    /// Mechanical/piezo tuner frequency correction [Hz].
    pub tuner_shift_hz: Vec<f64>,
    /// Equivalent mechanical wall displacement $-\delta f_{\text{tuner}} L_{\text{char}} / f_0$ [m].
    pub tuner_disp_m: Vec<f64>,
    /// Cold FEM resonant frequency $f_0$ [Hz].
    pub f0_hz: f64,
    /// Cold unloaded quality factor $Q_0(T_{\text{ref}})$.
    pub q0_ref: f64,
    /// Cold loaded quality factor $Q_L = Q_0 / (1 + \beta_c)$.
    pub q_loaded_ref: f64,
    /// Slater 3D FEM thermal frequency sensitivity $df/dT$ [Hz/K].
    pub df_dt_hz_per_k: f64,
    /// Analytic uniform-expansion sensitivity $-\alpha_{\text{CTE}} f_0$ [Hz/K].
    pub analytic_df_dt_hz_per_k: f64,
    pub energy_in_j: f64,
    pub energy_loss_j: f64,
    pub energy_stored_delta_j: f64,
    pub energy_balance_rel_err: f64,
}

/// Evaluates Lorentzian cavity reflection magnitude, $|S_{11}|$ [dB], and absorbed wall power [W].
#[inline]
fn cavity_lorentzian(p_in_w: f64, beta_c: f64, q0: f64, f_res_hz: f64, f_drive_hz: f64) -> (f64, f64) {
    let x = 2.0 * q0 * (f_res_hz - f_drive_hz) / f_drive_hz.max(1.0);
    let denom = (1.0 + beta_c).powi(2) + x * x;
    let p_wall = p_in_w * (4.0 * beta_c) / denom.max(1.0e-30);
    let num = (beta_c - 1.0).powi(2) + x * x;
    let gamma_mag = (num / denom.max(1.0e-30)).sqrt().clamp(0.0, 1.0);
    let s11_db = 20.0 * gamma_mag.max(1.0e-12).log10();
    (p_wall, s11_db)
}

/// Solves coupled 3D RF cavity eigenmode, Slater thermo-elastic detuning, $\sigma(T)$ wall-loss
/// $Q(T)$ drift, lumped thermal dynamics, and optional PI tuner compensation.
///
/// The cavity power equation uses the exact driven single-mode Lorentzian (Pozar 2011, Ch. 6):
/// $$P_{\text{wall}}(T, \Delta f) = \frac{4\beta_c}{(1 + \beta_c)^2 + (2 Q_0(T)\,\Delta f / f_{\text{drive}})^2} P_{\text{in}},$$
/// coupled implicitly via Backward Euler and safeguarded bisection/secant root solving at each step
/// so bistable detuning slopes remain unconditionally stable.
pub fn solve_rf_thermal_structural_detuning(
    cfg: &CavityDetuningConfig,
) -> Result<CavityDetuningResult, String> {
    if !(cfg.c_th_j_k.is_finite() && cfg.c_th_j_k > 0.0) {
        return Err("CavityDetuningConfig requires c_th_j_k > 0".into());
    }
    if !(cfg.g_th_w_k.is_finite() && cfg.g_th_w_k >= 0.0) {
        return Err("CavityDetuningConfig requires g_th_w_k >= 0".into());
    }
    if !(cfg.p_in_w.is_finite() && cfg.p_in_w >= 0.0 && cfg.beta_c.is_finite() && cfg.beta_c > 0.0) {
        return Err("CavityDetuningConfig requires p_in_w >= 0 and beta_c > 0".into());
    }
    if !(cfg.t_end_s.is_finite() && cfg.t_end_s > 0.0 && cfg.dt_s.is_finite() && cfg.dt_s > 0.0) {
        return Err("CavityDetuningConfig requires t_end_s > 0 and dt_s > 0".into());
    }
    if cfg.wall_material.sigma_at(cfg.temp_ref_k) <= 0.0 {
        return Err("CavityDetuningConfig wall_material must have positive conductivity at temp_ref_k".into());
    }

    let (mesh, tags, center, l_char) = match cfg.geometry {
        CavityGeometry::Rectangular { a_m, b_m, d_m, nx, ny, nz } => (
            RfTetMesh::rectangular_box(a_m, b_m, d_m, nx.max(2), ny.max(2), nz.max(2))?,
            vec![FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX],
            [0.5 * a_m, 0.5 * b_m, 0.5 * d_m],
            a_m,
        ),
        CavityGeometry::Cylindrical { radius_m, height_m, nr, ntheta, nz } => (
            RfTetMesh::cylinder(radius_m, height_m, nr.max(2), ntheta.max(8), nz.max(2))?,
            vec![FACE_CYL_WALL, FACE_CYL_BOTTOM, FACE_CYL_TOP],
            [0.0, 0.0, 0.5 * height_m],
            2.0 * radius_m,
        ),
        CavityGeometry::Spherical { radius_m, n_subdiv, nr } => (
            RfTetMesh::sphere_with_shells(radius_m, n_subdiv.max(1), nr.max(1))?,
            vec![FACE_SPHERE_SHELL],
            [0.0, 0.0, 0.0],
            2.0 * radius_m,
        ),
    };

    let mut wall_tags = BTreeMap::new();
    for tag in tags {
        wall_tags.insert(tag, cfg.wall_material.clone());
    }
    let regions = BTreeMap::new();
    let opts = CavityOptions {
        n_modes: 1,
        wall_tags,
        temp_k: cfg.temp_ref_k,
        refine_complex_q: false,
        ..Default::default()
    };
    let eig = solve_cavity_eigenmodes(&mesh, &regions, &opts)?;
    let mode = eig
        .modes
        .first()
        .ok_or_else(|| "solve_cavity_eigenmodes returned no modes".to_string())?;
    let f0_hz = mode.freq_hz;
    let q0_ref = mode.q_c;
    if !q0_ref.is_finite() || q0_ref <= 0.0 {
        return Err("cavity mode has non-finite unloaded Q0".into());
    }
    let q_loaded_ref = q0_ref / (1.0 + cfg.beta_c);
    let f_drive = cfg.f_drive_hz.unwrap_or(f0_hz).max(1.0);
    let cte = cfg.wall_material.temp_law.cte_1_k;

    // Evaluate exact 3D Slater thermal sensitivity for +1 K uniform expansion.
    let slater_1k = slater_cavity_detuning(
        &mesh,
        mode,
        &regions,
        Some(&cfg.wall_material),
        CavityDeformation::UniformThermalExpansion {
            alpha_cte_1_k: cte,
            delta_t_k: 1.0,
            center,
        },
        cfg.temp_ref_k + 1.0,
        cfg.temp_ref_k,
    )?;
    let df_dt_slater = slater_1k.delta_f_hz;
    let analytic_df_dt = -cte * f0_hz;
    let rs_ref = cfg.wall_material.surface_impedance(f0_hz, cfg.temp_ref_k).re.max(1.0e-30);

    let q_at_temp = |temp_k: f64, f_res_hz: f64| -> f64 {
        let rs_new = cfg.wall_material.surface_impedance(f_res_hz, temp_k).re;
        if rs_new > 0.0 {
            q0_ref * (rs_ref / rs_new) * (f_res_hz / f0_hz)
        } else {
            q0_ref
        }
    };
    let freq_at = |temp_k: f64, tuner_hz: f64| -> f64 {
        (f0_hz + df_dt_slater * (temp_k - cfg.temp_ref_k) + tuner_hz).max(1.0)
    };

    let n_steps = (cfg.t_end_s / cfg.dt_s).ceil().max(1.0) as usize;
    let dt = cfg.t_end_s / n_steps as f64;
    let c_dt = cfg.c_th_j_k / dt;

    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut temp_k = Vec::with_capacity(n_steps + 1);
    let mut freq_hz = Vec::with_capacity(n_steps + 1);
    let mut delta_f_hz = Vec::with_capacity(n_steps + 1);
    let mut q_factor = Vec::with_capacity(n_steps + 1);
    let mut p_wall_w = Vec::with_capacity(n_steps + 1);
    let mut s11_db = Vec::with_capacity(n_steps + 1);
    let mut tuner_shift_hz = Vec::with_capacity(n_steps + 1);
    let mut tuner_disp_m = Vec::with_capacity(n_steps + 1);

    let mut t_cur = cfg.temp_init_k;
    let mut tuner_int = 0.0_f64;
    let mut tuner_cur = 0.0_f64;
    let mut e_in = 0.0_f64;
    let mut e_loss = 0.0_f64;

    let f_init = freq_at(t_cur, tuner_cur);
    let q_init = q_at_temp(t_cur, f_init);
    let (pw0, s11_0) = cavity_lorentzian(cfg.p_in_w, cfg.beta_c, q_init, f_init, f_drive);

    times_s.push(0.0);
    temp_k.push(t_cur);
    freq_hz.push(f_init);
    delta_f_hz.push(f_init - f_drive);
    q_factor.push(q_init);
    p_wall_w.push(pw0);
    s11_db.push(s11_0);
    tuner_shift_hz.push(0.0);
    tuner_disp_m.push(0.0);

    for step in 1..=n_steps {
        let t_now = step as f64 * dt;

        // Optional closed-loop PI tuner drives f_res - f_drive -> 0.
        if cfg.tuner.enabled {
            let f_untuned = freq_at(t_cur, 0.0);
            let err_hz = f_drive - f_untuned; // desired total shift
            let u_unsat = cfg.tuner.kp_hz_per_hz * err_hz + cfg.tuner.ki_hz_per_hz_s * (tuner_int + (f_drive - freq_at(t_cur, tuner_cur)) * dt);
            let u_lim = cfg.tuner.max_shift_hz.abs();
            let u_sat = u_unsat.clamp(-u_lim, u_lim);
            let err_res = f_drive - freq_at(t_cur, tuner_cur);
            if !(u_unsat > u_lim && err_res > 0.0) && !(u_unsat < -u_lim && err_res < 0.0) {
                tuner_int += err_res * dt;
            }
            tuner_cur = u_sat;
        }

        // Implicit Backward Euler nonlinear solve:
        // F(T) = (C_th/dt)*(T - T_prev) + G_th*(T - T_amb) - P_wall(T, tuner) = 0.
        // Guaranteed root bracket: since 0 <= P_wall <= P_in, F(T_lo) <= 0 <= F(T_hi).
        let t_prev = t_cur;
        let residual = |t_val: f64| -> f64 {
            let f_r = freq_at(t_val, tuner_cur);
            let q_r = q_at_temp(t_val, f_r);
            let (pw, _) = cavity_lorentzian(cfg.p_in_w, cfg.beta_c, q_r, f_r, f_drive);
            c_dt * (t_val - t_prev) + cfg.g_th_w_k * (t_val - cfg.temp_amb_k) - pw
        };
        let denom_lin = c_dt + cfg.g_th_w_k;
        let t_lo = (c_dt * t_prev + cfg.g_th_w_k * cfg.temp_amb_k) / denom_lin;
        let t_hi = (c_dt * t_prev + cfg.g_th_w_k * cfg.temp_amb_k + cfg.p_in_w) / denom_lin;
        let (mut a_br, mut b_br) = (t_lo.min(t_hi) - 1.0e-6, t_lo.max(t_hi) + 1.0e-6);
        let mut fa = residual(a_br);
        for _ in 0..80 {
            let mid = 0.5 * (a_br + b_br);
            let fm = residual(mid);
            if fm.abs() <= 1.0e-14 * (1.0 + cfg.p_in_w) || (b_br - a_br).abs() <= 1.0e-14 * (1.0 + mid.abs()) {
                t_cur = mid;
                break;
            }
            if (fa <= 0.0 && fm <= 0.0) || (fa >= 0.0 && fm >= 0.0) {
                a_br = mid;
                fa = fm;
            } else {
                b_br = mid;
            }
            t_cur = 0.5 * (a_br + b_br);
        }

        let f_res = freq_at(t_cur, tuner_cur);
        let q_res = q_at_temp(t_cur, f_res);
        let (pw, s11) = cavity_lorentzian(cfg.p_in_w, cfg.beta_c, q_res, f_res, f_drive);
        let p_loss = cfg.g_th_w_k * (t_cur - cfg.temp_amb_k);
        e_in += pw * dt;
        e_loss += p_loss * dt;

        times_s.push(t_now);
        temp_k.push(t_cur);
        freq_hz.push(f_res);
        delta_f_hz.push(f_res - f_drive);
        q_factor.push(q_res);
        p_wall_w.push(pw);
        s11_db.push(s11);
        tuner_shift_hz.push(tuner_cur);
        tuner_disp_m.push(-tuner_cur * l_char / f0_hz);
    }

    let e_stored_delta = cfg.c_th_j_k * (t_cur - cfg.temp_init_k);
    let e_scale = e_in.abs().max(e_loss.abs()).max(e_stored_delta.abs()).max(1.0e-12);
    let energy_balance_rel_err = (e_in - e_loss - e_stored_delta).abs() / e_scale;

    Ok(CavityDetuningResult {
        times_s,
        temp_k,
        freq_hz,
        delta_f_hz,
        q_factor,
        p_wall_w,
        s11_db,
        tuner_shift_hz,
        tuner_disp_m,
        f0_hz,
        q0_ref,
        q_loaded_ref,
        df_dt_hz_per_k: df_dt_slater,
        analytic_df_dt_hz_per_k: analytic_df_dt,
        energy_in_j: e_in,
        energy_loss_j: e_loss,
        energy_stored_delta_j: e_stored_delta,
        energy_balance_rel_err,
    })
}

// =================================================================================================
// 3. RF <-> Electrical Circuit Harmonic Matching & Network Coupling
// =================================================================================================

/// One lumped RLC impedance/admittance branch inside a matching network.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RlcBranch {
    /// Resistance [$\Omega$] (`None` = absent).
    pub r_ohm: Option<f64>,
    /// Inductance [H] (`None` = absent).
    pub l_h: Option<f64>,
    /// Capacitance [F] (`None` = absent).
    pub c_f: Option<f64>,
    /// If `true`, R/L/C are connected in parallel; otherwise in series.
    pub parallel: bool,
}

impl RlcBranch {
    pub fn series_r(r_ohm: f64) -> Self {
        Self { r_ohm: Some(r_ohm), l_h: None, c_f: None, parallel: false }
    }

    pub fn series_l(l_h: f64) -> Self {
        Self { r_ohm: None, l_h: Some(l_h), c_f: None, parallel: false }
    }

    pub fn series_c(c_f: f64) -> Self {
        Self { r_ohm: None, l_h: None, c_f: Some(c_f), parallel: false }
    }

    pub fn series_rl(r_ohm: f64, l_h: f64) -> Self {
        Self { r_ohm: Some(r_ohm), l_h: Some(l_h), c_f: None, parallel: false }
    }

    pub fn shunt_r(r_ohm: f64) -> Self {
        Self { r_ohm: Some(r_ohm), l_h: None, c_f: None, parallel: true }
    }

    pub fn shunt_l(l_h: f64) -> Self {
        Self { r_ohm: None, l_h: Some(l_h), c_f: None, parallel: true }
    }

    pub fn shunt_c(c_f: f64) -> Self {
        Self { r_ohm: None, l_h: None, c_f: Some(c_f), parallel: true }
    }

    /// Evaluates branch series impedance $Z(\omega)$ [$\Omega$].
    pub fn impedance(&self, omega: f64) -> Result<C64, String> {
        if self.parallel {
            let y = self.admittance(omega)?;
            if y.norm() < 1.0e-30 {
                return Err("parallel RLC branch is an open circuit".into());
            }
            Ok(C64::new(1.0, 0.0) / y)
        } else {
            let mut z = C64::new(self.r_ohm.unwrap_or(0.0).max(0.0), 0.0);
            if let Some(l) = self.l_h {
                z += C64::new(0.0, omega * l.max(0.0));
            }
            if let Some(c) = self.c_f {
                if c > 0.0 {
                    z += C64::new(0.0, -1.0 / (omega * c));
                } else {
                    return Err("series capacitor requires c_f > 0".into());
                }
            }
            Ok(z)
        }
    }

    /// Evaluates branch shunt admittance $Y(\omega)$ [S].
    pub fn admittance(&self, omega: f64) -> Result<C64, String> {
        if !self.parallel {
            let z = self.impedance(omega)?;
            if z.norm() < 1.0e-30 {
                return Err("series RLC branch is a short circuit in shunt position".into());
            }
            Ok(C64::new(1.0, 0.0) / z)
        } else {
            let mut y = C64::new(0.0, 0.0);
            if let Some(r) = self.r_ohm {
                if r <= 0.0 {
                    return Err("parallel resistor requires r_ohm > 0".into());
                }
                y += C64::new(1.0 / r, 0.0);
            }
            if let Some(l) = self.l_h {
                if l <= 0.0 {
                    return Err("parallel inductor requires l_h > 0".into());
                }
                y += C64::new(0.0, -1.0 / (omega * l));
            }
            if let Some(c) = self.c_f {
                y += C64::new(0.0, omega * c.max(0.0));
            }
            Ok(y)
        }
    }
}

/// One ladder stage in a general matching network.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MatchingStage {
    Series(RlcBranch),
    Shunt(RlcBranch),
}

/// Lumped RLC matching network topology placed between source $(V_s, Z_s)$ and the RF load.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MatchingTopology {
    /// Direct connection (identity ABCD matrix).
    Direct,
    /// Series branch (source side) followed by shunt branch (load side).
    LSectionSeriesShunt {
        series: RlcBranch,
        shunt: RlcBranch,
    },
    /// Shunt branch (source side) followed by series branch (load side).
    LSectionShuntSeries {
        shunt: RlcBranch,
        series: RlcBranch,
    },
    /// $\Pi$-section: `shunt_in` → `series` → `shunt_out`.
    Pi {
        shunt_in: RlcBranch,
        series: RlcBranch,
        shunt_out: RlcBranch,
    },
    /// T-section: `series_in` → `shunt` → `series_out`.
    Tee {
        series_in: RlcBranch,
        shunt: RlcBranch,
        series_out: RlcBranch,
    },
    /// Arbitrary cascaded ladder ordered from source side to RF load side.
    Cascade(Vec<MatchingStage>),
}

impl MatchingTopology {
    /// Computes the $2 \times 2$ complex ABCD transmission matrix at angular frequency `omega`.
    pub fn abcd(&self, omega: f64) -> Result<[[C64; 2]; 2], String> {
        let one = C64::new(1.0, 0.0);
        let zero = C64::new(0.0, 0.0);
        let series_m = |b: &RlcBranch| -> Result<[[C64; 2]; 2], String> {
            Ok([[one, b.impedance(omega)?], [zero, one]])
        };
        let shunt_m = |b: &RlcBranch| -> Result<[[C64; 2]; 2], String> {
            Ok([[one, zero], [b.admittance(omega)?, one]])
        };
        let mut m = [[one, zero], [zero, one]];
        match self {
            Self::Direct => {}
            Self::LSectionSeriesShunt { series, shunt } => {
                m = NPortMatrix::cascade_abcd(series_m(series)?, shunt_m(shunt)?);
            }
            Self::LSectionShuntSeries { shunt, series } => {
                m = NPortMatrix::cascade_abcd(shunt_m(shunt)?, series_m(series)?);
            }
            Self::Pi { shunt_in, series, shunt_out } => {
                m = NPortMatrix::cascade_abcd(shunt_m(shunt_in)?, series_m(series)?);
                m = NPortMatrix::cascade_abcd(m, shunt_m(shunt_out)?);
            }
            Self::Tee { series_in, shunt, series_out } => {
                m = NPortMatrix::cascade_abcd(series_m(series_in)?, shunt_m(shunt)?);
                m = NPortMatrix::cascade_abcd(m, series_m(series_out)?);
            }
            Self::Cascade(stages) => {
                for st in stages {
                    let sm = match st {
                        MatchingStage::Series(b) => series_m(b)?,
                        MatchingStage::Shunt(b) => shunt_m(b)?,
                    };
                    m = NPortMatrix::cascade_abcd(m, sm);
                }
            }
        }
        Ok(m)
    }
}

/// Real-valued source, matching network, and port-2 termination specification for harmonic coupling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CircuitLoadSpec {
    /// Peak open-circuit source voltage amplitude $|V_s|$ [V].
    pub v_source_peak_v: f64,
    /// Source internal series resistance $R_s > 0$ [$\Omega$].
    pub r_source_ohm: f64,
    /// Source internal series reactance $X_s$ [$\Omega$].
    pub x_source_ohm: f64,
    /// Lumped RLC matching network between source and RF port 1.
    pub matching: MatchingTopology,
    /// Real termination resistance [$\Omega$] on port 2 when coupling a 2-port RF network.
    pub rf_port2_load_ohm: f64,
    /// Reference impedance $Z_0$ [$\Omega$] used by [`solve_rf_circuit_harmonic_zin`].
    pub z0_ohm: f64,
}

impl Default for CircuitLoadSpec {
    fn default() -> Self {
        Self {
            v_source_peak_v: 10.0,
            r_source_ohm: 50.0,
            x_source_ohm: 0.0,
            matching: MatchingTopology::Direct,
            rf_port2_load_ohm: 50.0,
            z0_ohm: 50.0,
        }
    }
}

/// Frequency-sweep coupling results returned by [`solve_rf_circuit_harmonic`].
#[derive(Clone, Debug, PartialEq)]
pub struct RfCircuitHarmonicResult {
    pub freqs_hz: Vec<f64>,
    /// Complex input impedance $Z_{\text{matched}}(f)$ seen by the source [$\Omega$].
    pub z_matched_ohm: Vec<C64>,
    /// Kurokawa power-wave reflection coefficient $\Gamma_{\text{in}} = (Z_{\text{matched}} - Z_s^*)/(Z_{\text{matched}} + Z_s)$.
    pub gamma_in: Vec<C64>,
    pub s11_db: Vec<f64>,
    pub vswr: Vec<f64>,
    /// Transducer power gain $G_T = P_{\text{rf,delivered}} / P_{\text{avail}}$ (linear).
    pub transducer_gain_linear: Vec<f64>,
    pub transducer_gain_db: Vec<f64>,
    pub p_avail_w: Vec<f64>,
    pub p_source_loss_w: Vec<f64>,
    pub p_match_loss_w: Vec<f64>,
    pub p_rf_delivered_w: Vec<f64>,
    /// Power delivered to port-2 load (`0.0` for 1-port RF networks) [W].
    pub p_port2_load_w: Vec<f64>,
    /// Power dissipated inside the 2-port RF network (`0.0` for 1-port RF loads) [W].
    pub p_rf_internal_loss_w: Vec<f64>,
    /// End-to-end transducer gain $P_{\text{port2}} / P_{\text{avail}}$ (for 2-port RF networks).
    pub gt_end_to_end_linear: Vec<f64>,
    /// Maximum relative power-conservation residual across all frequencies.
    pub power_balance_rel_err: f64,
}

/// Synthesizes an exact lossless L-section matching network matching a real source $R_s$ to a
/// complex load $Z_L = R_L + j X_L$ at `freq_hz` (Pozar 2011, §5.1, Eqs. 5.3–5.6).
pub fn design_l_section_match(
    freq_hz: f64,
    r_source_ohm: f64,
    z_load_re: f64,
    z_load_im: f64,
    high_pass: bool,
) -> Result<MatchingTopology, String> {
    if !(freq_hz > 0.0 && r_source_ohm > 0.0 && z_load_re > 0.0) {
        return Err("design_l_section_match requires freq_hz > 0, r_source_ohm > 0, z_load_re > 0".into());
    }
    let omega = 2.0 * PI * freq_hz;
    let rs = r_source_ohm;
    let rl = z_load_re;
    let xl = z_load_im;

    let series_from_x = |x: f64| -> RlcBranch {
        if x >= 0.0 {
            RlcBranch::series_l(x / omega)
        } else {
            RlcBranch::series_c(-1.0 / (omega * x))
        }
    };
    let shunt_from_b = |b: f64| -> RlcBranch {
        if b >= 0.0 {
            RlcBranch::shunt_c(b / omega)
        } else {
            RlcBranch::shunt_l(-1.0 / (omega * b))
        }
    };

    if (rl - rs).abs() <= 1.0e-12 * rs && xl.abs() <= 1.0e-12 * rs {
        return Ok(MatchingTopology::Direct);
    }

    if rl >= rs {
        // Series reactance on source side, shunt susceptance across load (Pozar Eq. 5.3).
        let denom = rl * rl + xl * xl;
        let disc = (rl / rs) * (denom - rs * rl);
        if disc < 0.0 {
            return Err("design_l_section_match discriminant negative".into());
        }
        let sgn = if high_pass { -1.0 } else { 1.0 };
        let b = (xl + sgn * disc.sqrt()) / denom;
        if b.abs() < 1.0e-15 {
            return Ok(MatchingTopology::Cascade(vec![MatchingStage::Series(series_from_x(-xl))]));
        }
        let x = 1.0 / b + xl * rs / rl - rs / (b * rl);
        Ok(MatchingTopology::LSectionSeriesShunt {
            series: series_from_x(x),
            shunt: shunt_from_b(b),
        })
    } else {
        // Shunt susceptance across source, series reactance toward load (Pozar Eq. 5.6).
        let sgn = if high_pass { -1.0 } else { 1.0 };
        let x = sgn * (rl * (rs - rl)).sqrt() - xl;
        let b = sgn * ((rs - rl) / rl).sqrt() / rs;
        Ok(MatchingTopology::LSectionShuntSeries {
            shunt: shunt_from_b(b),
            series: series_from_x(x),
        })
    }
}

/// Couples a frequency-swept 1-port or 2-port complex RF scattering matrix $S(f)$ to a Thevenin
/// source $(V_s, Z_s)$ and lumped RLC matching network across `freqs_hz`.
pub fn solve_rf_circuit_harmonic(
    freqs_hz: &[f64],
    s_matrices: &[NPortMatrix],
    spec: &CircuitLoadSpec,
) -> Result<RfCircuitHarmonicResult, String> {
    if freqs_hz.is_empty() || freqs_hz.len() != s_matrices.len() {
        return Err("solve_rf_circuit_harmonic requires non-empty freqs_hz matching s_matrices.len()".into());
    }
    if !(spec.r_source_ohm.is_finite() && spec.r_source_ohm > 0.0) {
        return Err("CircuitLoadSpec requires r_source_ohm > 0".into());
    }
    let nf = freqs_hz.len();
    let zs = C64::new(spec.r_source_ohm, spec.x_source_ohm);
    let vs = C64::new(spec.v_source_peak_v, 0.0);
    let p_avail_const = (spec.v_source_peak_v * spec.v_source_peak_v) / (8.0 * spec.r_source_ohm);

    let mut z_matched_ohm = Vec::with_capacity(nf);
    let mut gamma_in = Vec::with_capacity(nf);
    let mut s11_db = Vec::with_capacity(nf);
    let mut vswr = Vec::with_capacity(nf);
    let mut transducer_gain_linear = Vec::with_capacity(nf);
    let mut transducer_gain_db = Vec::with_capacity(nf);
    let mut p_avail_w = Vec::with_capacity(nf);
    let mut p_source_loss_w = Vec::with_capacity(nf);
    let mut p_match_loss_w = Vec::with_capacity(nf);
    let mut p_rf_delivered_w = Vec::with_capacity(nf);
    let mut p_port2_load_w = Vec::with_capacity(nf);
    let mut p_rf_internal_loss_w = Vec::with_capacity(nf);
    let mut gt_end_to_end_linear = Vec::with_capacity(nf);
    let mut max_rel_err = 0.0_f64;

    for (&f, s_mat) in freqs_hz.iter().zip(s_matrices.iter()) {
        if !(f.is_finite() && f > 0.0) {
            return Err("all frequencies in solve_rf_circuit_harmonic must be > 0".into());
        }
        let omega = 2.0 * PI * f;
        let z0_1 = s_mat.z0[0];
        let (gamma_rf1, gamma_l2, s21_opt, s22_opt) = match s_mat.n_ports {
            1 => (s_mat.get(0, 0), C64::new(0.0, 0.0), None, None),
            2 => {
                let z0_2 = s_mat.z0[1];
                let zl2 = C64::new(spec.rf_port2_load_ohm.max(0.0), 0.0);
                let gl2 = (zl2 - z0_2) / (zl2 + z0_2);
                let s11 = s_mat.get(0, 0);
                let s12 = s_mat.get(0, 1);
                let s21 = s_mat.get(1, 0);
                let s22 = s_mat.get(1, 1);
                let g1 = s11 + (s12 * s21 * gl2) / (C64::new(1.0, 0.0) - s22 * gl2);
                (g1, gl2, Some(s21), Some(s22))
            }
            n => return Err(format!("solve_rf_circuit_harmonic supports 1- or 2-port S-matrices, got {n}")),
        };

        let denom_z = C64::new(1.0, 0.0) - gamma_rf1;
        if denom_z.norm() < 1.0e-15 {
            return Err(format!("RF load at {f:.3e} Hz is an ideal open circuit (Gamma = +1)"));
        }
        let z_rf = C64::new(z0_1, 0.0) * (C64::new(1.0, 0.0) + gamma_rf1) / denom_z;
        let abcd = spec.matching.abcd(omega)?;
        let (a_m, b_m, c_m, d_m) = (abcd[0][0], abcd[0][1], abcd[1][0], abcd[1][1]);
        let denom_m = c_m * z_rf + d_m;
        if denom_m.norm() < 1.0e-30 {
            return Err(format!("matching network transform singular at {f:.3e} Hz"));
        }
        let z_match = (a_m * z_rf + b_m) / denom_m;
        let z_tot = zs + z_match;
        if z_tot.norm() < 1.0e-30 {
            return Err(format!("source + matched load impedance singular at {f:.3e} Hz"));
        }

        let i1 = vs / z_tot;
        let v1 = z_match * i1;
        let p_src_supplied = 0.5 * (vs * i1.conj()).re;
        let p_src = 0.5 * i1.norm_sqr() * spec.r_source_ohm;
        let p_in_net = 0.5 * (v1 * i1.conj()).re;

        let det = a_m * d_m - b_m * c_m;
        if det.norm() < 1.0e-30 {
            return Err(format!("matching network ABCD matrix singular at {f:.3e} Hz"));
        }
        let v_l = (d_m * v1 - b_m * i1) / det;
        let i_l = (-c_m * v1 + a_m * i1) / det;
        let p_rf = 0.5 * (v_l * i_l.conj()).re;
        let p_match = p_in_net - p_rf;

        let (p_p2, p_rf_loss) = if let (Some(s21), Some(s22)) = (s21_opt, s22_opt) {
            let a1 = (v_l + z0_1 * i_l) / (2.0 * z0_1.sqrt());
            let b2 = s21 * a1 / (C64::new(1.0, 0.0) - s22 * gamma_l2);
            let a2 = gamma_l2 * b2;
            let p2 = 0.5 * (b2.norm_sqr() - a2.norm_sqr());
            (p2, p_rf - p2)
        } else {
            (0.0, 0.0)
        };

        let rel_err = (p_src_supplied - (p_src + p_match + p_rf)).abs() / p_src_supplied.abs().max(1.0e-18);
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }

        // Kurokawa power-wave reflection coefficient against complex source impedance Z_s.
        let gam = (z_match - zs.conj()) / (z_match + zs);
        let gm = gam.norm().min(1.0);
        let s11_val = 20.0 * gm.max(1.0e-15).log10();
        let vswr_val = if gm >= 1.0 - 1.0e-12 {
            1.0e12
        } else {
            (1.0 + gm) / (1.0 - gm)
        };
        let gt = if p_avail_const > 0.0 { p_rf / p_avail_const } else { 0.0 };
        let gt_db = 10.0 * gt.max(1.0e-15).log10();
        let gt_e2e = if s21_opt.is_some() && p_avail_const > 0.0 {
            p_p2 / p_avail_const
        } else {
            gt
        };

        z_matched_ohm.push(z_match);
        gamma_in.push(gam);
        s11_db.push(s11_val);
        vswr.push(vswr_val);
        transducer_gain_linear.push(gt);
        transducer_gain_db.push(gt_db);
        p_avail_w.push(p_avail_const);
        p_source_loss_w.push(p_src);
        p_match_loss_w.push(p_match);
        p_rf_delivered_w.push(p_rf);
        p_port2_load_w.push(p_p2);
        p_rf_internal_loss_w.push(p_rf_loss);
        gt_end_to_end_linear.push(gt_e2e);
    }

    Ok(RfCircuitHarmonicResult {
        freqs_hz: freqs_hz.to_vec(),
        z_matched_ohm,
        gamma_in,
        s11_db,
        vswr,
        transducer_gain_linear,
        transducer_gain_db,
        p_avail_w,
        p_source_loss_w,
        p_match_loss_w,
        p_rf_delivered_w,
        p_port2_load_w,
        p_rf_internal_loss_w,
        gt_end_to_end_linear,
        power_balance_rel_err: max_rel_err,
    })
}

/// Convenience wrapper for [`solve_rf_circuit_harmonic`] taking a 1-port input impedance sweep
/// `z_in_ohm(f)` [$\Omega$] directly.
pub fn solve_rf_circuit_harmonic_zin(
    freqs_hz: &[f64],
    z_in_ohm: &[C64],
    spec: &CircuitLoadSpec,
) -> Result<RfCircuitHarmonicResult, String> {
    if freqs_hz.len() != z_in_ohm.len() {
        return Err("freqs_hz and z_in_ohm lengths must match".into());
    }
    let z0 = spec.z0_ohm.max(1.0e-6);
    let mut s_mats = Vec::with_capacity(z_in_ohm.len());
    for &z in z_in_ohm {
        let s = (z - z0) / (z + z0);
        s_mats.push(NPortMatrix::new(1, vec![s], vec![z0])?);
    }
    solve_rf_circuit_harmonic(freqs_hz, &s_mats, spec)
}

// =================================================================================================
// 4. RF <-> Electrical Circuit Live Transient Co-Simulation
// =================================================================================================

/// Shockley diode I-V and differential conductance $dI/dV$ with overflow-safe linear continuation.
fn shockley_diode_iv_g(v: f64, i_sat: f64, n_vt: f64, r_series: f64) -> (f64, f64) {
    let nvt = n_vt.max(1.0e-4);
    let isat = i_sat.max(1.0e-18);
    let eval_intr = |vd: f64| -> (f64, f64) {
        let x = vd / nvt;
        if x > 40.0 {
            let e40 = 40.0_f64.exp();
            let g = isat * e40 / nvt;
            (isat * (e40 * (1.0 + (x - 40.0)) - 1.0), g)
        } else if x < -40.0 {
            (-isat, 1.0e-15)
        } else {
            let ex = x.exp();
            (isat * (ex - 1.0), isat * ex / nvt)
        }
    };
    if r_series <= 1.0e-12 {
        return eval_intr(v);
    }
    let mut vd = v.clamp(-10.0, 40.0 * nvt);
    for _ in 0..30 {
        let (id, gd) = eval_intr(vd);
        let f = vd + r_series * id - v;
        let df = 1.0 + r_series * gd;
        let dv = f / df;
        vd -= dv.clamp(-5.0 * nvt, 5.0 * nvt);
        if dv.abs() <= 1.0e-13 * (1.0 + vd.abs()) {
            break;
        }
    }
    let (id, gd) = eval_intr(vd);
    (id, gd / (1.0 + r_series * gd))
}

/// Configuration for [`solve_rf_circuit_transient_tline`]: Bergeron transmission line driven by a
/// CW RF source feeding a nonlinear Schottky diode + parallel RC rectifier / envelope detector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RectifierCircuitSpec {
    /// RF carrier frequency [Hz].
    pub freq_hz: f64,
    /// Peak open-circuit source voltage amplitude [V].
    pub v_source_amp_v: f64,
    /// Source resistance $R_s$ [$\Omega$].
    pub r_source_ohm: f64,
    /// Smooth raised-cosine envelope turn-on duration [RF periods].
    pub ramp_periods: f64,
    /// Transmission line characteristic impedance $Z_0$ [$\Omega$].
    pub z0_ohm: f64,
    /// Physical transmission line length $\ell$ [m].
    pub line_length_m: f64,
    /// Transmission line phase velocity $v$ [m/s].
    pub line_velocity_m_s: f64,
    /// Distortionless attenuation constant $\alpha$ [Np/m].
    pub line_atten_np_m: f64,
    /// Schottky diode saturation current $I_s$ [A] (typical silicon/GaAs Schottky: $10^{-8}$–$10^{-6}$ A).
    pub diode_i_sat_a: f64,
    /// Diode thermal voltage product $n V_T$ [V] (typically `0.028`–`0.05` V).
    pub diode_n_vt_v: f64,
    /// Diode ohmic series resistance $R_{s,d}$ [$\Omega$].
    pub diode_r_series_ohm: f64,
    /// Rectifier DC load resistance $R_{\text{load}}$ [$\Omega$].
    pub r_load_ohm: f64,
    /// Rectifier filter capacitor $C_{\text{load}}$ [F] (`0.0` = unfiltered half-wave load).
    pub c_load_f: f64,
    /// Total transient simulation time [s].
    pub t_end_s: f64,
    /// Fixed time step $\Delta t < \ell / v$ [s].
    pub dt_s: f64,
}

impl Default for RectifierCircuitSpec {
    fn default() -> Self {
        Self {
            freq_hz: 1.0e9,
            v_source_amp_v: 4.0,
            r_source_ohm: 50.0,
            ramp_periods: 2.0,
            z0_ohm: 50.0,
            line_length_m: 0.15,
            line_velocity_m_s: 2.0e8, // delay = 0.75 ns
            line_atten_np_m: 0.0,
            diode_i_sat_a: 1.0e-6,
            diode_n_vt_v: 0.028,
            diode_r_series_ohm: 5.0,
            r_load_ohm: 500.0,
            c_load_f: 20.0e-12,
            t_end_s: 30.0e-9,
            dt_s: 2.0e-11,
        }
    }
}

/// Real-valued results returned by [`solve_rf_circuit_transient_tline`] and
/// [`solve_rf_circuit_transient_fdtd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RfCircuitTransientResult {
    pub times_s: Vec<f64>,
    /// Line input / source-side voltage [V].
    pub v_in_v: Vec<f64>,
    /// Line input / source-side current entering RF domain [A].
    pub i_in_a: Vec<f64>,
    /// Coupled RF port voltage [V] (Port B rectifier anode in tline; FDTD port voltage in FDTD).
    pub v_port_v: Vec<f64>,
    /// Coupled RF port current [A] (current entering rectifier in tline; entering EM grid in FDTD).
    pub i_port_a: Vec<f64>,
    /// Rectified DC output voltage $V_{\text{dc}}(t)$ [V] (empty for FDTD port runs).
    pub v_dc_out_v: Vec<f64>,
    pub v_dc_avg_v: f64,
    pub v_dc_ripple_pp_v: f64,
    pub p_rf_available_w: f64,
    pub p_rf_in_avg_w: f64,
    pub p_load_avg_w: f64,
    pub p_dc_out_avg_w: f64,
    pub p_load_total_w: f64,
    pub p_diode_loss_w: f64,
    /// System RF-to-DC efficiency $P_{\text{dc,out}} / P_{\text{rf,in}}$.
    pub rf_to_dc_efficiency: f64,
    /// Diode-rectifier stage efficiency $P_{\text{dc,out}} / P_{\text{rect,in}}$.
    pub rectifier_efficiency: f64,
    /// Cumulative energy delivered to the RF/rectifier port [J].
    pub energy_delivered_j: f64,
    /// Relative discrete energy-conservation residual across the coupled nonlinear/circuit stage.
    pub energy_balance_rel_err: f64,
    /// Maximum voltage difference [V] vs standalone `LumpedPort` (when requested in FDTD).
    pub standalone_max_v_diff_v: Option<f64>,
    /// Maximum current difference [A] vs standalone `LumpedPort` (when requested in FDTD).
    pub standalone_max_i_diff_a: Option<f64>,
}

/// Live transient co-simulation coupling a [`BergeronLine`] Norton companion
/// `(g_eq, i_hist_a, i_hist_b)` to a CW RF source and a nonlinear Schottky diode + parallel RC
/// rectifier load solved by exact scalar-reduced damped Newton–Raphson at every step.
pub fn solve_rf_circuit_transient_tline(
    spec: &RectifierCircuitSpec,
) -> Result<RfCircuitTransientResult, String> {
    if !(spec.freq_hz > 0.0 && spec.r_source_ohm > 0.0 && spec.z0_ohm > 0.0) {
        return Err("RectifierCircuitSpec requires positive freq_hz, r_source_ohm, z0_ohm".into());
    }
    if !(spec.line_length_m > 0.0 && spec.line_velocity_m_s > 0.0 && spec.line_atten_np_m >= 0.0) {
        return Err("RectifierCircuitSpec requires positive line_length_m, line_velocity_m_s and non-negative line_atten_np_m".into());
    }
    if !(spec.r_load_ohm > 0.0 && spec.c_load_f >= 0.0 && spec.t_end_s > 0.0 && spec.dt_s > 0.0) {
        return Err("RectifierCircuitSpec requires r_load_ohm > 0, c_load_f >= 0, t_end_s > 0, dt_s > 0".into());
    }
    let delay_s = spec.line_length_m / spec.line_velocity_m_s;
    if spec.dt_s >= delay_s {
        return Err(format!(
            "Bergeron co-simulation requires dt_s ({:.3e} s) < line delay ({:.3e} s)",
            spec.dt_s, delay_s
        ));
    }

    let mut line = BergeronLine::new(spec.z0_ohm, delay_s, spec.line_atten_np_m * spec.line_length_m)?;
    let wf = Waveform::Sinusoid {
        freq_hz: spec.freq_hz,
        ramp_periods: spec.ramp_periods,
        amp: spec.v_source_amp_v,
    };

    let n_steps = (spec.t_end_s / spec.dt_s).ceil().max(1.0) as usize;
    let dt = spec.t_end_s / n_steps as f64;
    let g_s = 1.0 / spec.r_source_ohm;
    let g_l = 1.0 / spec.r_load_ohm;
    let g_c = 2.0 * spec.c_load_f / dt; // exact trapezoidal rule companion conductance

    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut v_in_v = Vec::with_capacity(n_steps + 1);
    let mut i_in_a = Vec::with_capacity(n_steps + 1);
    let mut v_port_v = Vec::with_capacity(n_steps + 1);
    let mut i_port_a = Vec::with_capacity(n_steps + 1);
    let mut v_dc_out_v = Vec::with_capacity(n_steps + 1);

    let mut v_dc_prev = 0.0_f64;
    let mut i_c_prev = 0.0_f64;
    let mut v_b_prev = 0.0_f64;
    let mut i_d_prev = 0.0_f64;
    let mut v_d_prev = 0.0_f64;
    let mut e_rect_in = 0.0_f64;
    let mut e_diode = 0.0_f64;
    let mut e_rload = 0.0_f64;
    let mut vd_guess = 0.0_f64;

    let mut p_in_samples = Vec::with_capacity(n_steps + 1);
    let mut p_rect_samples = Vec::with_capacity(n_steps + 1);
    let mut p_diode_samples = Vec::with_capacity(n_steps + 1);
    let mut p_rload_samples = Vec::with_capacity(n_steps + 1);

    line.commit_step(0.0, 0.0, 0.0, 0.0, 0.0);
    times_s.push(0.0);
    v_in_v.push(0.0);
    i_in_a.push(0.0);
    v_port_v.push(0.0);
    i_port_a.push(0.0);
    v_dc_out_v.push(0.0);
    p_in_samples.push(0.0);
    p_rect_samples.push(0.0);
    p_diode_samples.push(0.0);
    p_rload_samples.push(0.0);

    for step in 1..=n_steps {
        let t = step as f64 * dt;
        let (g_eq, i_hist_a, i_hist_b) = line.norton_companion(t);

        // Port A: Thevenin source (V_s, R_s) driving Bergeron Norton companion.
        let v_s = wf.eval(t);
        let v_a = (v_s * g_s - i_hist_a) / (g_s + g_eq);
        let i_a = g_eq * v_a + i_hist_a; // entering line at A

        // Port B: Exact scalar reduction in diode voltage V_d = V_b - V_dc.
        // V_b = (-I_hist_b - I_d) / g_eq,  V_dc = (-I_hist_c + I_d) / (g_l + g_c).
        let i_hist_c = -g_c * v_dc_prev - i_c_prev;
        let g_out = g_l + g_c;
        let v_th = (-i_hist_b / g_eq) - (-i_hist_c / g_out);
        let r_th = (1.0 / g_eq) + (1.0 / g_out);

        let mut vd = vd_guess;
        for _ in 0..40 {
            let (id, gd) = shockley_diode_iv_g(vd, spec.diode_i_sat_a, spec.diode_n_vt_v, spec.diode_r_series_ohm);
            let f = vd + r_th * id - v_th;
            let df = 1.0 + r_th * gd;
            let step_v = f / df;
            vd -= step_v.clamp(-10.0 * spec.diode_n_vt_v.max(0.025), 10.0 * spec.diode_n_vt_v.max(0.025));
            if step_v.abs() <= 1.0e-13 * (1.0 + vd.abs()) {
                break;
            }
        }
        vd_guess = vd;
        let (i_d, _) = shockley_diode_iv_g(vd, spec.diode_i_sat_a, spec.diode_n_vt_v, spec.diode_r_series_ohm);
        let v_b = (-i_hist_b - i_d) / g_eq;
        let i_b_into_line = -i_d;
        let v_dc = (-i_hist_c + i_d) / g_out;
        let i_c = g_c * v_dc + i_hist_c;

        // Midpoint-consistent trapezoidal energy accounting matching the trapezoidal capacitor rule
        // (Delta E_C = 0.5*(V^n+V^{n-1}) * 0.5*(I_C^n+I_C^{n-1}) * dt) identically to machine precision.
        let p_in = v_a * i_a;
        let p_rect = v_b * i_d;
        let p_diode = vd * i_d;
        let p_rload = v_dc * v_dc * g_l;
        let v_b_mid = 0.5 * (v_b_prev + v_b);
        let i_d_mid = 0.5 * (i_d_prev + i_d);
        let v_d_mid = 0.5 * (v_d_prev + vd);
        let v_dc_mid = 0.5 * (v_dc_prev + v_dc);
        e_rect_in += v_b_mid * i_d_mid * dt;
        e_diode += v_d_mid * i_d_mid * dt;
        e_rload += v_dc_mid * v_dc_mid * g_l * dt;

        line.commit_step(t, v_a, i_a, v_b, i_b_into_line);
        v_dc_prev = v_dc;
        i_c_prev = i_c;
        v_b_prev = v_b;
        i_d_prev = i_d;
        v_d_prev = vd;

        times_s.push(t);
        v_in_v.push(v_a);
        i_in_a.push(i_a);
        v_port_v.push(v_b);
        i_port_a.push(i_d); // current flowing from line into rectifier
        v_dc_out_v.push(v_dc);
        p_in_samples.push(p_in);
        p_rect_samples.push(p_rect);
        p_diode_samples.push(p_diode);
        p_rload_samples.push(p_rload);
    }

    let e_c_stored = 0.5 * spec.c_load_f * v_dc_prev * v_dc_prev;
    let e_scale = e_rect_in.abs().max(e_diode + e_rload + e_c_stored).max(1.0e-18);
    let energy_balance_rel_err = (e_rect_in - (e_diode + e_rload + e_c_stored)).abs() / e_scale;

    // Steady-state metrics over integer RF periods inside the final 25% of simulation.
    let period = 1.0 / spec.freq_hz;
    let steps_per_period = (period / dt).round().max(1.0) as usize;
    let target_win = (n_steps / 4).max(steps_per_period);
    let n_periods = (target_win / steps_per_period).max(1);
    let win_len = (n_periods * steps_per_period).min(n_steps);
    let start_idx = v_dc_out_v.len() - win_len;

    let mut v_dc_sum = 0.0_f64;
    let mut v_dc_min = f64::INFINITY;
    let mut v_dc_max = f64::NEG_INFINITY;
    let mut p_in_sum = 0.0_f64;
    let mut p_rect_sum = 0.0_f64;
    let mut p_diode_sum = 0.0_f64;
    let mut p_rload_sum = 0.0_f64;
    for i in start_idx..v_dc_out_v.len() {
        let v = v_dc_out_v[i];
        v_dc_sum += v;
        if v < v_dc_min {
            v_dc_min = v;
        }
        if v > v_dc_max {
            v_dc_max = v;
        }
        p_in_sum += p_in_samples[i];
        p_rect_sum += p_rect_samples[i];
        p_diode_sum += p_diode_samples[i];
        p_rload_sum += p_rload_samples[i];
    }
    let inv_w = 1.0 / win_len as f64;
    let v_dc_avg = v_dc_sum * inv_w;
    let v_dc_ripple_pp = (v_dc_max - v_dc_min).max(0.0);
    let p_rf_in_avg = p_in_sum * inv_w;
    let p_load_avg = p_rect_sum * inv_w;
    let p_diode_loss = p_diode_sum * inv_w;
    let p_load_total = p_rload_sum * inv_w;
    let p_dc_out_avg = v_dc_avg * v_dc_avg * g_l;
    let p_rf_avail = spec.v_source_amp_v * spec.v_source_amp_v / (8.0 * spec.r_source_ohm);
    let rf_to_dc_eff = if p_rf_in_avg > 1.0e-18 {
        (p_dc_out_avg / p_rf_in_avg).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rect_eff = if p_load_avg > 1.0e-18 {
        (p_dc_out_avg / p_load_avg).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(RfCircuitTransientResult {
        times_s,
        v_in_v,
        i_in_a,
        v_port_v,
        i_port_a,
        v_dc_out_v,
        v_dc_avg_v: v_dc_avg,
        v_dc_ripple_pp_v: v_dc_ripple_pp,
        p_rf_available_w: p_rf_avail,
        p_rf_in_avg_w: p_rf_in_avg,
        p_load_avg_w: p_load_avg,
        p_dc_out_avg_w: p_dc_out_avg,
        p_load_total_w: p_load_total,
        p_diode_loss_w: p_diode_loss,
        rf_to_dc_efficiency: rf_to_dc_eff,
        rectifier_efficiency: rect_eff,
        energy_delivered_j: e_rect_in,
        energy_balance_rel_err,
        standalone_max_v_diff_v: None,
        standalone_max_i_diff_a: None,
    })
}

/// Lumped source + series RL + parallel RLC port circuit specification for live 3D FDTD co-simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RlcCircuitPortSpec {
    pub port_id: usize,
    /// Series Thevenin source resistance $R_s > 0$ [$\Omega$].
    pub r_source_ohm: f64,
    /// Optional series source inductance $L_s$ [H].
    pub l_series_h: Option<f64>,
    /// Optional shunt resistance $R_p$ [$\Omega$] across the Yee port terminals.
    pub r_parallel_ohm: Option<f64>,
    /// Optional shunt capacitance $C_p$ [F] across the Yee port terminals.
    pub c_parallel_f: Option<f64>,
    /// Optional shunt inductance $L_p$ [H] across the Yee port terminals.
    pub l_parallel_h: Option<f64>,
    /// Open-circuit source excitation waveform $v_s(t)$ [V].
    pub waveform: Waveform,
}

/// Stateful Norton-companion circuit implementing [`CircuitPortStep`] for direct embedding in a
/// 3D Yee FDTD grid (`Fdtd3dGrid::run_with_circuit_trait`).
///
/// Enforces exact trapezoidal discretization for reactive branches ($L_s, C_p, L_p$) and reduces
/// identically to a standalone resistive `LumpedPort` when `l_series_h`, `r_parallel_ohm`,
/// `c_parallel_f`, and `l_parallel_h` are all `None`.
pub struct RlcCircuitPort {
    spec: RlcCircuitPortSpec,
    v_s_prev: f64,
    i_s_prev: f64,
    i_c_prev: f64,
    i_l_prev: f64,
    v_prev: f64,
    // Step cache from step() consumed in record().
    cached_dt: f64,
    cached_vs: f64,
    cached_g_src: f64,
    cached_i_src: f64,
    cached_g_p: f64,
    cached_g_c: f64,
    cached_i_hist_c: f64,
    cached_g_l: f64,
    cached_i_hist_l: f64,
    // Accumulated circuit energy balance terms [J].
    pub energy_source_j: f64,
    pub energy_to_em_j: f64,
    pub energy_resistor_j: f64,
}

impl RlcCircuitPort {
    pub fn new(spec: RlcCircuitPortSpec) -> Result<Self, String> {
        if !(spec.r_source_ohm.is_finite() && spec.r_source_ohm > 0.0) {
            return Err("RlcCircuitPort requires r_source_ohm > 0".into());
        }
        if let Some(ls) = spec.l_series_h {
            if ls < 0.0 || !ls.is_finite() {
                return Err("RlcCircuitPort requires l_series_h >= 0".into());
            }
        }
        if let Some(rp) = spec.r_parallel_ohm {
            if rp <= 0.0 || !rp.is_finite() {
                return Err("RlcCircuitPort requires r_parallel_ohm > 0".into());
            }
        }
        if let Some(cp) = spec.c_parallel_f {
            if cp < 0.0 || !cp.is_finite() {
                return Err("RlcCircuitPort requires c_parallel_f >= 0".into());
            }
        }
        if let Some(lp) = spec.l_parallel_h {
            if lp <= 0.0 || !lp.is_finite() {
                return Err("RlcCircuitPort requires l_parallel_h > 0".into());
            }
        }
        Ok(Self {
            spec,
            v_s_prev: 0.0,
            i_s_prev: 0.0,
            i_c_prev: 0.0,
            i_l_prev: 0.0,
            v_prev: 0.0,
            cached_dt: 0.0,
            cached_vs: 0.0,
            cached_g_src: 0.0,
            cached_i_src: 0.0,
            cached_g_p: 0.0,
            cached_g_c: 0.0,
            cached_i_hist_c: 0.0,
            cached_g_l: 0.0,
            cached_i_hist_l: 0.0,
            energy_source_j: 0.0,
            energy_to_em_j: 0.0,
            energy_resistor_j: 0.0,
        })
    }

    /// Instantaneous energy stored in the circuit's reactive elements [J].
    pub fn reactive_energy_j(&self) -> f64 {
        let ls = self.spec.l_series_h.unwrap_or(0.0);
        let cp = self.spec.c_parallel_f.unwrap_or(0.0);
        let lp = self.spec.l_parallel_h.unwrap_or(0.0);
        0.5 * ls * self.i_s_prev * self.i_s_prev
            + 0.5 * cp * self.v_prev * self.v_prev
            + 0.5 * lp * self.i_l_prev * self.i_l_prev
    }
}

impl CircuitPortStep for RlcCircuitPort {
    fn step(&mut self, port_id: usize, time_s: f64, dt_s: f64, v_prev_v: f64) -> (f64, f64) {
        if port_id != self.spec.port_id {
            return (0.0, 0.0);
        }
        let v_s = self.spec.waveform.eval(time_s);
        let r_s = self.spec.r_source_ohm;
        let l_s = self.spec.l_series_h.unwrap_or(0.0);
        let (g_src, i_src) = if l_s > 0.0 {
            let a = 2.0 * l_s / dt_s;
            let g = 1.0 / (r_s + a);
            let i = g * (v_s + self.v_s_prev - v_prev_v + (a - r_s) * self.i_s_prev);
            (g, i)
        } else {
            (1.0 / r_s, v_s / r_s)
        };
        let g_p = self.spec.r_parallel_ohm.map_or(0.0, |r| 1.0 / r);
        let c_p = self.spec.c_parallel_f.unwrap_or(0.0);
        let (g_c, i_hist_c) = if c_p > 0.0 {
            let g = 2.0 * c_p / dt_s;
            (g, -g * v_prev_v - self.i_c_prev)
        } else {
            (0.0, 0.0)
        };
        let l_p = self.spec.l_parallel_h.unwrap_or(0.0);
        let (g_l, i_hist_l) = if l_p > 0.0 {
            let g = dt_s / (2.0 * l_p);
            (g, self.i_l_prev + g * v_prev_v)
        } else {
            (0.0, 0.0)
        };

        self.cached_dt = dt_s;
        self.cached_vs = v_s;
        self.cached_g_src = g_src;
        self.cached_i_src = i_src;
        self.cached_g_p = g_p;
        self.cached_g_c = g_c;
        self.cached_i_hist_c = i_hist_c;
        self.cached_g_l = g_l;
        self.cached_i_hist_l = i_hist_l;

        // I_into_em = i_eq - g_eq * V_port.
        let g_eq = g_src + g_p + g_c + g_l;
        let i_eq = i_src - i_hist_c - i_hist_l;
        (g_eq, i_eq)
    }

    fn record(&mut self, port_id: usize, _time_s: f64, v_v: f64, i_into_em_a: f64) {
        if port_id != self.spec.port_id {
            return;
        }
        let dt = self.cached_dt;
        let i_s = self.cached_i_src - self.cached_g_src * v_v;
        let i_c = self.cached_g_c * v_v + self.cached_i_hist_c;
        let i_l = self.cached_g_l * v_v + self.cached_i_hist_l;
        let i_rp = self.cached_g_p * v_v;

        self.energy_source_j += self.cached_vs * i_s * dt;
        self.energy_to_em_j += v_v * i_into_em_a * dt;
        self.energy_resistor_j += (self.spec.r_source_ohm * i_s * i_s + v_v * i_rp) * dt;

        self.v_s_prev = self.cached_vs;
        self.i_s_prev = i_s;
        self.i_c_prev = i_c;
        self.i_l_prev = i_l;
        self.v_prev = v_v;
    }
}

/// Optional homogeneous dielectric block placed inside the 3D FDTD co-simulation grid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FdtdDielectricBox {
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
    pub k0: usize,
    pub k1: usize,
    pub eps_r: f64,
    pub sigma_s_m: f64,
}

/// Configuration for [`solve_rf_circuit_transient_fdtd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FdtdCircuitCoSimConfig {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub cfl: f64,
    pub n_steps: usize,
    pub boundaries: FdtdBoundaries,
    pub port_axis: FdtdAxis,
    pub port_i: usize,
    pub port_j: usize,
    pub port_k: usize,
    pub port_n_series: usize,
    pub circuit: RlcCircuitPortSpec,
    pub dielectric_box: Option<FdtdDielectricBox>,
    /// When `true` and the circuit is purely resistive `(V_s, R_s)`, runs a parallel standalone
    /// `LumpedPort` grid and reports exact maximum voltage/current discrepancies.
    pub compare_with_lumped_port: bool,
}

/// Live transient 3D FDTD ↔ lumped RLC circuit co-simulation using [`RlcCircuitPort`] and
/// `Fdtd3dGrid::run_with_circuit_trait`.
pub fn solve_rf_circuit_transient_fdtd(
    cfg: &FdtdCircuitCoSimConfig,
) -> Result<RfCircuitTransientResult, String> {
    if cfg.nx < 3 || cfg.ny < 3 || cfg.nz < 3 {
        return Err("FdtdCircuitCoSimConfig requires nx, ny, nz >= 3".into());
    }
    if !(cfg.dx > 0.0 && cfg.dy > 0.0 && cfg.dz > 0.0 && cfg.n_steps >= 1) {
        return Err("FdtdCircuitCoSimConfig requires positive dx, dy, dz and n_steps >= 1".into());
    }

    let make_base_grid = || -> Fdtd3dGrid {
        let mut gcfg = Fdtd3dConfig::new(cfg.nx, cfg.ny, cfg.nz, cfg.dx, cfg.dy, cfg.dz, cfg.n_steps);
        gcfg.cfl = cfg.cfl;
        gcfg.boundaries = cfg.boundaries;
        let mut grid = Fdtd3dGrid::new(gcfg);
        if let Some(bx) = cfg.dielectric_box {
            let mat_id = grid.add_material(FdtdMaterial::dielectric("load", bx.eps_r, bx.sigma_s_m));
            grid.fill_box(bx.i0, bx.i1, bx.j0, bx.j1, bx.k0, bx.k1, mat_id);
        }
        grid
    };

    let mut grid = make_base_grid();
    grid.add_circuit_port(CircuitPort {
        id: cfg.circuit.port_id,
        axis: cfg.port_axis,
        i: cfg.port_i,
        j: cfg.port_j,
        k: cfg.port_k,
        n_series: cfg.port_n_series.max(1),
    });
    let mut circuit = RlcCircuitPort::new(cfg.circuit)?;
    let res = grid.run_with_circuit_trait(&mut circuit);

    let trace = res
        .ports
        .iter()
        .find(|p| p.port_id == cfg.circuit.port_id)
        .ok_or_else(|| "coupled circuit port trace missing from Fdtd3dResult".to_string())?;

    let is_pure_r = cfg.circuit.l_series_h.unwrap_or(0.0) == 0.0
        && cfg.circuit.r_parallel_ohm.is_none()
        && cfg.circuit.c_parallel_f.unwrap_or(0.0) == 0.0
        && cfg.circuit.l_parallel_h.unwrap_or(0.0) == 0.0;
    let (diff_v, diff_i) = if cfg.compare_with_lumped_port && is_pure_r {
        let mut ref_grid = make_base_grid();
        ref_grid.add_lumped_port(LumpedPort {
            id: cfg.circuit.port_id,
            axis: cfg.port_axis,
            i: cfg.port_i,
            j: cfg.port_j,
            k: cfg.port_k,
            n_series: cfg.port_n_series.max(1),
            z0_ohm: cfg.circuit.r_source_ohm,
            r_source_ohm: cfg.circuit.r_source_ohm,
            waveform: Some(cfg.circuit.waveform),
        });
        let ref_res = ref_grid.run();
        if let Some(rt) = ref_res.ports.first() {
            let max_dv = trace
                .voltage_v
                .iter()
                .zip(&rt.voltage_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_di = trace
                .current_a
                .iter()
                .zip(&rt.current_a)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            (Some(max_dv), Some(max_di))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let e_react = circuit.reactive_energy_j();
    let e_rhs = circuit.energy_to_em_j + circuit.energy_resistor_j + e_react;
    let e_scale = circuit.energy_source_j.abs().max(e_rhs.abs()).max(1.0e-18);
    let rel_err = (circuit.energy_source_j - e_rhs).abs() / e_scale;
    let v_amp = cfg.circuit.waveform.peak_amp();
    let p_avail = v_amp * v_amp / (8.0 * cfg.circuit.r_source_ohm);
    let t_tot = (res.steps_run.max(1) as f64) * res.dt_s;
    let p_avg = circuit.energy_to_em_j / t_tot;

    Ok(RfCircuitTransientResult {
        times_s: res.time_s,
        v_in_v: trace.voltage_v.clone(),
        i_in_a: trace.current_a.clone(),
        v_port_v: trace.voltage_v.clone(),
        i_port_a: trace.current_a.clone(),
        v_dc_out_v: Vec::new(),
        v_dc_avg_v: 0.0,
        v_dc_ripple_pp_v: 0.0,
        p_rf_available_w: p_avail,
        p_rf_in_avg_w: p_avg,
        p_load_avg_w: p_avg,
        p_dc_out_avg_w: 0.0,
        p_load_total_w: p_avg,
        p_diode_loss_w: 0.0,
        rf_to_dc_efficiency: 0.0,
        rectifier_efficiency: 0.0,
        energy_delivered_j: circuit.energy_to_em_j,
        energy_balance_rel_err: rel_err,
        standalone_max_v_diff_v: diff_v,
        standalone_max_i_diff_a: diff_i,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beer_lambert_analytic_satisfies_ode_and_uniform_limit() {
        let (l, q0, two_alpha, k_th, tl, tr) = (0.04, 2.0e5, 35.0, 0.6, 300.0, 315.0);
        assert!((analytic_beer_lambert_steady_temp(0.0, l, q0, two_alpha, k_th, tl, tr) - tl).abs() < 1e-12);
        assert!((analytic_beer_lambert_steady_temp(l, l, q0, two_alpha, k_th, tl, tr) - tr).abs() < 1e-12);
        let h = 1.0e-5;
        let x = 0.017;
        let tm = analytic_beer_lambert_steady_temp(x - h, l, q0, two_alpha, k_th, tl, tr);
        let t0 = analytic_beer_lambert_steady_temp(x, l, q0, two_alpha, k_th, tl, tr);
        let tp = analytic_beer_lambert_steady_temp(x + h, l, q0, two_alpha, k_th, tl, tr);
        let lhs = -k_th * (tp - 2.0 * t0 + tm) / (h * h);
        let rhs = q0 * (-two_alpha * x).exp();
        assert!((lhs - rhs).abs() / rhs < 1e-5, "lhs={lhs} rhs={rhs}");

        // Uniform heating limit (2*alpha -> 0): T(L/2) = 0.5*(tl+tr) + q0*L^2/(8*k).
        let t_mid = analytic_beer_lambert_steady_temp(0.5 * l, l, q0, 1.0e-8, k_th, tl, tl);
        let exact_mid = tl + q0 * l * l / (8.0 * k_th);
        assert!((t_mid - exact_mid).abs() < 1e-7, "t_mid={t_mid} exact={exact_mid}");
    }

    #[test]
    fn heating_1d_matches_beer_lambert_and_conserves_energy() {
        // Temperature-independent lossy dielectric with matched back face gives exact Beer-Lambert profile.
        let mat = RfMaterial::dielectric("LossyTest", 4.0, 0.25, 1000.0, 1000.0, 1.0);
        let freq = 2.45e9;
        let omega = 2.0 * PI * freq;
        let er = mat.eps_r_eff(freq, 300.0);
        let k = C64::new(omega / C0, 0.0) * er.sqrt();
        let alpha = (-k.im).max(0.0);
        let eta_s = C64::new(ETA0, 0.0) / er.sqrt();
        let r0 = (eta_s - ETA0) / (eta_s + ETA0);
        let l = 0.04;
        let area = 0.01;
        let p_in = 100.0;
        let i_trans0 = (p_in / area) * (1.0 - r0.norm_sqr());
        let q0 = 2.0 * alpha * i_trans0;

        let mut errs = Vec::new();
        for &nx in &[20usize, 40] {
            let cfg = MicrowaveHeatingConfig {
                freq_hz: freq,
                slab_length_m: l,
                area_m2: area,
                incident_power_w: p_in,
                material: mat.clone(),
                backing: SlabBacking::Matched,
                n_x: nx,
                t_init_k: 300.0,
                t_ambient_k: 300.0,
                h_left_w_m2_k: 0.0,
                h_right_w_m2_k: 0.0,
                emissivity_left: 0.0,
                emissivity_right: 0.0,
                t_end_s: 2000.0,
                dt_s: 20.0,
                dirichlet_left_k: Some(300.0),
                dirichlet_right_k: Some(300.0),
                ..Default::default()
            };
            let res = solve_microwave_heating_1d(&cfg).unwrap();
            assert!(res.energy_balance_rel_err < 1e-11, "energy err = {}", res.energy_balance_rel_err);
            let max_err = res
                .x_m
                .iter()
                .zip(&res.final_temp_k)
                .map(|(&x, &t)| (t - analytic_beer_lambert_steady_temp(x, l, q0, 2.0 * alpha, 1.0, 300.0, 300.0)).abs())
                .fold(0.0_f64, f64::max);
            errs.push(max_err);
        }
        assert!(errs[1] < 0.05, "steady Beer-Lambert err = {}", errs[1]);
        assert!(errs[1] < errs[0], "refinement must reduce error: {:?}", errs);
    }

    #[test]
    fn heating_1d_kaatze_water_feedback_radiation_and_pid() {
        let mut cfg = MicrowaveHeatingConfig {
            freq_hz: 2.45e9,
            slab_length_m: 0.03,
            area_m2: 0.01,
            incident_power_w: 300.0,
            material: RfMaterial::distilled_water(),
            backing: SlabBacking::Pec,
            n_x: 30,
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_left_w_m2_k: 12.0,
            h_right_w_m2_k: 5.0,
            emissivity_left: 0.9,
            emissivity_right: 0.0,
            t_end_s: 40.0,
            dt_s: 1.0,
            ..Default::default()
        };
        let open = solve_microwave_heating_1d(&cfg).unwrap();
        assert!(open.energy_balance_rel_err < 1e-11);
        assert!(open.t_max_k.last().unwrap() > &(cfg.t_init_k + 5.0));
        assert!(open.s21_mag.iter().all(|&s| s == 0.0));
        assert!(
            (open.reflection_power_frac[0] + open.absorption_frac[0] - 1.0).abs() < 1e-12,
            "Poynting balance failed"
        );
        // Heating Kaatze water shifts permittivity and reflection coefficient.
        assert!((open.s11_mag.last().unwrap() - open.s11_mag[0]).abs() > 1e-3);

        // PID temperature controller regulates peak temperature toward setpoint.
        cfg.pid = PidControlConfig {
            enabled: true,
            t_setpoint_k: 315.0,
            kp: 120.0,
            ki: 0.5,
            kd: 20.0,
            p_min_w: 0.0,
            p_max_w: 800.0,
        };
        cfg.t_end_s = 200.0;
        let pid_res = solve_microwave_heating_1d(&cfg).unwrap();
        assert!(pid_res.energy_balance_rel_err < 1e-11);
        let t_final = *pid_res.t_max_k.last().unwrap();
        assert!((t_final - 315.0).abs() < 1.5, "PID t_final={t_final}");
    }

    #[test]
    fn heating_2d_waveguide_te10_conserves_energy_and_heats() {
        // Empty WR-340 waveguide check: zero absorption, |S21| ~ 1, |S11| ~ 0.
        let mut cfg = MicrowaveHeatingConfig {
            freq_hz: 2.45e9,
            slab_length_m: 0.16,
            incident_power_w: 200.0,
            material: RfMaterial::dielectric("VacuumLike", 1.0, 0.0, 1000.0, 1000.0, 1.0),
            backing: SlabBacking::Air,
            n_x: 16,
            n_y: 8,
            t_end_s: 2.0,
            dt_s: 1.0,
            ..Default::default()
        };
        let empty = solve_microwave_heating_2d(&cfg).unwrap();
        assert!(empty.s11_mag[0] < 0.02, "empty s11={}", empty.s11_mag[0]);
        assert!((empty.s21_mag[0] - 1.0).abs() < 0.02, "empty s21={}", empty.s21_mag[0]);

        // Lossy ceramic dielectric load inside WR-340.
        cfg.material = RfMaterial {
            temp_law: super::super::materials::TempLaw {
                t_ref_k: 293.15,
                alpha_eps: -1.5e-3,
                alpha_tan_d: 2.0e-3,
                alpha_rho: 0.0,
                cte_1_k: 0.0,
            },
            ..RfMaterial::dielectric("LossyCeramic", 4.0, 0.2, 1800.0, 900.0, 1.5)
        };
        cfg.t_end_s = 20.0;
        cfg.dt_s = 2.0;
        let res = solve_microwave_heating_2d(&cfg).unwrap();
        assert!(res.energy_balance_rel_err < 1e-11, "2D thermal err={}", res.energy_balance_rel_err);
        let poynting_err = (res.reflection_power_frac[0] + res.transmission_power_frac[0] + res.absorption_frac[0] - 1.0).abs();
        assert!(poynting_err < 0.02, "2D Poynting err={poynting_err}");
        assert!(res.t_max_k.last().unwrap() > &(cfg.t_init_k + 0.5));
        assert!((res.s11_mag.last().unwrap() - res.s11_mag[0]).abs() > 1e-5);
    }

    #[test]
    fn cavity_detuning_slater_q_drift_and_pi_tuner() {
        let mut cfg = CavityDetuningConfig {
            geometry: CavityGeometry::Rectangular {
                a_m: 0.04,
                b_m: 0.02,
                d_m: 0.03,
                nx: 4,
                ny: 3,
                nz: 4,
            },
            wall_material: RfMaterial::copper(),
            p_in_w: 800.0,
            beta_c: 1.0,
            c_th_j_k: 100.0,
            g_th_w_k: 10.0,
            t_end_s: 120.0,
            dt_s: 1.0,
            ..Default::default()
        };
        let open = solve_rf_thermal_structural_detuning(&cfg).unwrap();
        assert!(open.energy_balance_rel_err < 1e-11);
        assert!(
            (open.df_dt_hz_per_k / open.analytic_df_dt_hz_per_k - 1.0).abs() < 0.03,
            "slater={} analytic={}",
            open.df_dt_hz_per_k,
            open.analytic_df_dt_hz_per_k
        );
        let t_end = *open.temp_k.last().unwrap();
        assert!(t_end > cfg.temp_init_k + 10.0);
        // Heating copper lowers both resonant frequency (CTE) and Q0 (resistivity rise).
        assert!(*open.delta_f_hz.last().unwrap() < 0.0);
        assert!(*open.q_factor.last().unwrap() < open.q0_ref);
        // Self-limiting Lorentzian reduces absorbed power below incident peak on resonance.
        assert!(*open.p_wall_w.last().unwrap() < cfg.p_in_w);

        // Closed-loop PI tuner tracks drive frequency back toward zero detuning.
        cfg.tuner = CavityTunerConfig {
            enabled: true,
            kp_hz_per_hz: 0.9,
            ki_hz_per_hz_s: 0.5,
            max_shift_hz: 2.0e7,
        };
        let tuned = solve_rf_thermal_structural_detuning(&cfg).unwrap();
        assert!(tuned.energy_balance_rel_err < 1e-11);
        assert!(
            tuned.delta_f_hz.last().unwrap().abs() < 0.05 * open.delta_f_hz.last().unwrap().abs(),
            "tuned df={} vs open df={}",
            tuned.delta_f_hz.last().unwrap(),
            open.delta_f_hz.last().unwrap()
        );
    }

    #[test]
    fn circuit_harmonic_l_match_and_power_balance() {
        let f0 = 2.45e9;
        let z_load = C64::new(120.0, -45.0);
        let match_net = design_l_section_match(f0, 50.0, z_load.re, z_load.im, false).unwrap();
        let spec = CircuitLoadSpec {
            v_source_peak_v: 10.0,
            r_source_ohm: 50.0,
            x_source_ohm: 0.0,
            matching: match_net,
            rf_port2_load_ohm: 50.0,
            z0_ohm: 50.0,
        };
        let res = solve_rf_circuit_harmonic_zin(&[f0], &[z_load], &spec).unwrap();
        assert!(res.power_balance_rel_err < 1e-13);
        assert!(res.s11_db[0] < -100.0, "S11={} dB", res.s11_db[0]);
        assert!((res.transducer_gain_linear[0] - 1.0).abs() < 1e-12);
        assert!((res.vswr[0] - 1.0).abs() < 1e-10);
        assert!(res.p_match_loss_w[0].abs() < 1e-12);

        // Lossy Pi network coupled to a dissipative 2-port attenuator (6 dB pad).
        let a = 0.5_f64;
        let s_2p = NPortMatrix::new(
            2,
            vec![C64::new(0.0, 0.0), C64::new(a, 0.0), C64::new(a, 0.0), C64::new(0.0, 0.0)],
            vec![50.0, 50.0],
        )
        .unwrap();
        let pi_spec = CircuitLoadSpec {
            matching: MatchingTopology::Pi {
                shunt_in: RlcBranch::shunt_r(200.0),
                series: RlcBranch::series_rl(10.0, 1.0e-9),
                shunt_out: RlcBranch::shunt_c(1.0e-12),
            },
            ..spec
        };
        let r2 = solve_rf_circuit_harmonic(&[f0], &[s_2p], &pi_spec).unwrap();
        assert!(r2.power_balance_rel_err < 1e-13);
        assert!(r2.p_match_loss_w[0] > 0.0);
        assert!(r2.p_rf_internal_loss_w[0] > 0.0);
        assert!((r2.p_port2_load_w[0] / r2.p_rf_delivered_w[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn transient_tline_schottky_rectifier_energy_and_dc_output() {
        let spec = RectifierCircuitSpec {
            c_load_f: 10.0e-12,
            t_end_s: 80.0e-9,
            dt_s: 2.5e-11,
            ..Default::default()
        };
        let res = solve_rf_circuit_transient_tline(&spec).unwrap();
        assert!(res.energy_balance_rel_err < 1e-11, "rect err={}", res.energy_balance_rel_err);
        assert!(res.v_dc_avg_v > 0.5, "v_dc_avg={}", res.v_dc_avg_v);
        assert!(res.rectifier_efficiency > 0.1 && res.rectifier_efficiency < 1.0);
        assert!(res.p_diode_loss_w > 0.0);

        // Larger filter capacitor reduces steady-state peak-to-peak output ripple (~1/C scaling).
        let mut big_c = spec.clone();
        big_c.c_load_f = 40.0e-12;
        let res_big = solve_rf_circuit_transient_tline(&big_c).unwrap();
        assert!(res_big.energy_balance_rel_err < 1e-11);
        assert!(
            res_big.v_dc_ripple_pp_v < 0.4 * res.v_dc_ripple_pp_v,
            "ripple big={} vs small={}",
            res_big.v_dc_ripple_pp_v,
            res.v_dc_ripple_pp_v
        );
    }

    #[test]
    fn transient_fdtd_rlc_circuit_matches_standalone_lumped_port() {
        let base = FdtdCircuitCoSimConfig {
            nx: 12,
            ny: 12,
            nz: 12,
            dx: 0.005,
            dy: 0.005,
            dz: 0.005,
            cfl: 0.9,
            n_steps: 60,
            boundaries: FdtdBoundaries::all_pec(),
            port_axis: FdtdAxis::Z,
            port_i: 6,
            port_j: 6,
            port_k: 5,
            port_n_series: 1,
            circuit: RlcCircuitPortSpec {
                port_id: 1,
                r_source_ohm: 50.0,
                l_series_h: None,
                r_parallel_ohm: None,
                c_parallel_f: None,
                l_parallel_h: None,
                waveform: Waveform::Gaussian {
                    t0_s: 2.0e-10,
                    tau_s: 6.0e-11,
                    amp: 1.0,
                },
            },
            dielectric_box: None,
            compare_with_lumped_port: true,
        };
        let res_r = solve_rf_circuit_transient_fdtd(&base).unwrap();
        assert!(res_r.energy_balance_rel_err < 1e-12, "fdtd R err={}", res_r.energy_balance_rel_err);
        assert!(res_r.standalone_max_v_diff_v.unwrap() < 1e-12);
        assert!(res_r.standalone_max_i_diff_a.unwrap() < 1e-12);
        assert!(res_r.energy_delivered_j > 0.0);

        // Full RLC Norton companion port (series L + parallel RC/L) runs stably and delivers energy.
        let mut rlc = base;
        rlc.circuit.l_series_h = Some(1.0e-9);
        rlc.circuit.r_parallel_ohm = Some(200.0);
        rlc.circuit.c_parallel_f = Some(0.5e-12);
        rlc.circuit.l_parallel_h = Some(10.0e-9);
        rlc.compare_with_lumped_port = false;
        let res_rlc = solve_rf_circuit_transient_fdtd(&rlc).unwrap();
        assert!(res_rlc.energy_delivered_j > 0.0);
        assert!(res_rlc.v_port_v.iter().all(|v| v.is_finite()));
        assert!(res_rlc.i_port_a.iter().all(|i| i.is_finite()));
    }
}
