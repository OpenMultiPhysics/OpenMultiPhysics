//! Nonlinear Klippel electro-dynamic transducer model for loudspeakers, micro-speakers, and
//! linear resonant actuators (LRAs), with 2-way Rayleigh baffled-piston acoustic radiation
//! coupling, THD & two-tone IMD distortion analysis, polar directivity, haptic burst metrics,
//! and direct psychoacoustic / binaural WAV rendering via [`crate::psychoacoustics`].
//!
//! # Governing equations (SI units)
//!
//! ## 1. Nonlinear Klippel electro-mechanical ODEs (Klippel, *JAES* 54(10), 2006)
//!
//! With coil displacement $x$ [m], velocity $u = \dot{x}$ [m/s], current $i$ [A], and polynomial
//! nonlinearities:
//!
//! ```text
//! Bl(x)    = sum_{k=0}^n b_k * x^k                                   [T*m]
//! K_ms(x)  = sum_{k=0}^n k_k * x^k,  F_k(x) = integral_0^x K_ms(s)ds [N]
//! L_e(x,i) = (sum_{k=0}^n l_k * x^k) * (1 + l_i1 * i + l_i2 * i^2)   [H]
//! ```
//!
//! The coupled electrical and mechanical equations (satisfying exact electromechanical energy
//! conservation including magnetic co-energy reluctance force) are:
//!
//! ```text
//! L_inc(x, i) * di/dt = v(t) - R_e * i - (Bl(x) + i * dL_e/dx) * u
//! M_ms * du/dt        = Bl(x) * i + 0.5 * i^2 * (dL_e/dx) - R_ms * u - F_k(x) - K_box * x - F_rad
//! ```
//!
//! where $L_{\text{inc}}(x, i) = L_e(x, i) + i\,\partial L_e / \partial i$, $K_{\text{box}} = \rho_0 c_0^2 S_d^2 / V_b$
//! is the optional closed-box air stiffness, and $F_{\text{rad}}$ is the 2-way acoustic radiation load.
//!
//! ## 2. Two-way Rayleigh / Beranek acoustic radiation impedance coupling
//!
//! For a baffled circular piston of effective radius $a = \sqrt{S_d / \pi}$:
//! * **Frequency domain**: exact Rayleigh impedance
//!   $Z_{\text{rad}}(\omega) = \rho_0 c_0 S_d \big(R_1(2ka) + j X_1(2ka)\big)$ via
//!   [`super::special::piston_impedance`].
//! * **Time domain**: passive 2-element Beranek radiation network (auxiliary state $v_r$ [m/s])
//!   with $M_{ar} = \frac{8}{3\pi} \rho_0 a S_d$ and $R_{a1} = \frac{128}{9\pi^2} \rho_0 c_0 S_d$:
//!   ```text
//!   F_rad = R_a1 * (u - v_r),    M_ar * dv_r/dt = F_rad
//!   ```
//!   which reproduces BOTH the exact low-frequency Rayleigh added air mass $\frac{8}{3}\rho_0 a^3$
//!   and the exact low-frequency radiation resistance $\frac{1}{2}\rho_0 c_0 S_d (ka)^2$ while
//!   guaranteeing passivity ($P_{\text{rad}} = F_{\text{rad}} u = \frac{d}{dt}(\frac{1}{2}M_{ar} v_r^2) + F_{\text{rad}}^2 / R_{a1}$).
//!
//! ## 3. Polar directivity
//!
//! Baffled circular piston far-field directivity factor (Pierce *Acoustics*, ch. 5):
//!
//! ```text
//! D(theta, f) = 2 * J_1(k * a * sin(theta)) / (k * a * sin(theta)),    D(0, f) = 1
//! ```
//!
//! evaluated with [`super::special::j1`].

use super::special::{j1, piston_impedance};
use crate::psychoacoustics::{
    AirProperties, FieldType, HrtfModel, ListenerPose, LoudnessResult, TonalityResult, Weighting,
    analyze_tonality, equivalent_level, pa_to_db_spl, render_binaural_moving_source, rfft,
    roughness, sharpness, write_stereo_wav, zwicker_loudness,
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Evaluates polynomial $\sum_{k=0}^{n-1} c_k x^k$ via Horner's rule.
#[inline]
fn eval_poly(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluates derivative $\sum_{k=1}^{n-1} k c_k x^{k-1}$.
#[inline]
fn eval_poly_deriv(coeffs: &[f64], x: f64) -> f64 {
    if coeffs.len() <= 1 {
        return 0.0;
    }
    let mut acc = 0.0;
    for (k, &c) in coeffs.iter().enumerate().skip(1).rev() {
        acc = acc * x + (k as f64) * c;
    }
    acc
}

/// Evaluates antiderivative $\int_0^x \sum_{k=0}^{n-1} c_k \xi^k d\xi = \sum_{k=0}^{n-1} \frac{c_k}{k+1} x^{k+1}$.
#[inline]
fn eval_poly_integral(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for (k, &c) in coeffs.iter().enumerate().rev() {
        acc = acc * x + c / ((k + 1) as f64);
    }
    acc * x
}

/// Nonlinear Klippel electro-dynamic transducer parameters (loudspeaker, micro-speaker, or haptic LRA).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KlippelTransducer {
    pub name: String,
    /// Voice-coil DC resistance $R_e$ [$\Omega$].
    pub re_ohm: f64,
    /// Mechanical moving mass (excluding fluid-loading air mass) $M_{ms}$ [kg].
    pub m_ms_kg: f64,
    /// Mechanical suspension damping resistance $R_{ms}$ [N·s/m].
    pub r_ms_ns_per_m: f64,
    /// Effective radiating diaphragm area $S_d$ [m²].
    pub sd_m2: f64,
    /// Force-factor polynomial coefficients $[b_0, b_1, b_2, \dots]$ for $Bl(x) = \sum b_k x^k$ [T·m].
    pub bl_coeffs: Vec<f64>,
    /// Suspension incremental stiffness polynomial $[k_0, k_1, k_2, \dots]$ for $K_{ms}(x) = \sum k_k x^k$ [N/m].
    pub kms_coeffs: Vec<f64>,
    /// Position-dependent inductance polynomial $[l_0, l_1, l_2, \dots]$ for $L_x(x) = \sum l_k x^k$ [H].
    pub le_x_coeffs: Vec<f64>,
    /// Current-dependent inductance modulation $(l_{i1}, l_{i2})$ in $L_e(x,i) = L_x(x)(1 + l_{i1} i + l_{i2} i^2)$.
    pub le_i_coeffs: [f64; 2],
    /// Optional closed-box enclosure net air volume $V_b$ [m³] (`None` = infinite baffle / free air).
    pub box_volume_m3: Option<f64>,
    /// Whether 2-way Rayleigh acoustic radiation loading (added air mass + radiation damping) is active.
    pub acoustic_loading: bool,
    /// Ambient air density $\rho_0$ [kg/m³].
    pub rho_air: f64,
    /// Speed of sound $c_0$ [m/s].
    pub c_air: f64,
}

impl KlippelTransducer {
    /// Effective circular piston radius $a = \sqrt{S_d / \pi}$ [m].
    pub fn piston_radius_m(&self) -> f64 {
        (self.sd_m2.max(1e-12) / PI).sqrt()
    }

    /// Low-frequency baffled-piston radiation air mass $M_{ar} = \frac{8}{3\pi} \rho_0 a S_d$ [kg]
    /// (front side only; double for open-back unbaffled).
    pub fn radiation_air_mass_kg(&self) -> f64 {
        if !self.acoustic_loading {
            return 0.0;
        }
        (8.0 / (3.0 * PI)) * self.rho_air * self.piston_radius_m() * self.sd_m2
    }

    /// Closed-box air stiffness $K_{\text{box}} = \rho_0 c_0^2 S_d^2 / V_b$ [N/m] (`0.0` if infinite baffle).
    pub fn box_stiffness_n_per_m(&self) -> f64 {
        match self.box_volume_m3 {
            Some(vb) if vb > 0.0 => self.rho_air * self.c_air * self.c_air * self.sd_m2 * self.sd_m2 / vb,
            _ => 0.0,
        }
    }

    /// Evaluates $Bl(x)$ [T·m], clamped non-negative for numerical safety at extreme excursion.
    #[inline]
    pub fn bl(&self, x: f64) -> f64 {
        eval_poly(&self.bl_coeffs, x).max(0.0)
    }

    /// Evaluates incremental suspension stiffness $K_{ms}(x)$ [N/m].
    #[inline]
    pub fn kms(&self, x: f64) -> f64 {
        eval_poly(&self.kms_coeffs, x).max(1e-3)
    }

    /// Evaluates conservative suspension restoring force $F_k(x) = \int_0^x K_{ms}(\xi)\,d\xi$ [N].
    #[inline]
    pub fn restoring_force(&self, x: f64) -> f64 {
        eval_poly_integral(&self.kms_coeffs, x)
    }

    /// Evaluates $(L_e(x, i), \partial L_e / \partial x, L_{\text{inc}}(x, i))$ [H, H/m, H].
    #[inline]
    pub fn inductance_terms(&self, x: f64, i: f64) -> (f64, f64, f64) {
        let lx = eval_poly(&self.le_x_coeffs, x).max(1e-7);
        let dlx_dx = eval_poly_deriv(&self.le_x_coeffs, x);
        let [li1, li2] = self.le_i_coeffs;
        let fi = (1.0 + li1 * i + li2 * i * i).max(0.2);
        let dfi_di = li1 + 2.0 * li2 * i;
        let le = lx * fi;
        let dle_dx = dlx_dx * fi;
        let l_inc = (le + i * lx * dfi_di).max(1e-7);
        (le, dle_dx, l_inc)
    }

    /// Linearized small-signal Thiele–Small parameters at $x = 0, i = 0$.
    pub fn small_signal_thiele_small(&self) -> ThieleSmallSummary {
        let bl0 = self.bl(0.0);
        let k_tot = self.kms(0.0) + self.box_stiffness_n_per_m();
        let m_tot = self.m_ms_kg + self.radiation_air_mass_kg();
        let fs_hz = (k_tot / m_tot.max(1e-12)).sqrt() / (2.0 * PI);
        let ws = 2.0 * PI * fs_hz;
        let q_ms = ws * m_tot / self.r_ms_ns_per_m.max(1e-12);
        let q_es = ws * m_tot * self.re_ohm / (bl0 * bl0).max(1e-12);
        let q_ts = (q_ms * q_es) / (q_ms + q_es).max(1e-12);
        let vas_m3 = self.rho_air * self.c_air * self.c_air * self.sd_m2 * self.sd_m2 / self.kms(0.0).max(1e-9);
        let eta0 = (4.0 * PI * PI / self.c_air.powi(3)) * fs_hz.powi(3) * vas_m3 / q_es.max(1e-9);
        let sensitivity_db_1w_1m = 112.1 + 10.0 * eta0.max(1e-12).log10();
        ThieleSmallSummary {
            fs_hz,
            q_ms,
            q_es,
            q_ts,
            m_tot_kg: m_tot,
            k_tot_n_per_m: k_tot,
            vas_m3,
            eta0,
            sensitivity_db_1w_1m,
        }
    }

    /// Exact small-signal frequency-domain electrical impedance $Z_e(f)$ [$\Omega$],
    /// cone velocity per volt $U(f)/V$ [(m/s)/V], and baffled on-axis far-field pressure per volt
    /// at distance `r_m` [Pa/V], using the exact Rayleigh piston radiation impedance.
    pub fn small_signal_frf(&self, freq_hz: f64, r_m: f64) -> (Complex64, Complex64, Complex64) {
        let w = 2.0 * PI * freq_hz.max(1e-6);
        let bl0 = self.bl(0.0);
        let (le0, _, _) = self.inductance_terms(0.0, 0.0);
        let k_tot = self.kms(0.0) + self.box_stiffness_n_per_m();

        let z_rad = if self.acoustic_loading {
            let k = w / self.c_air;
            let a = self.piston_radius_m();
            let (r1, x1) = piston_impedance(2.0 * k * a);
            Complex64::new(r1, x1) * (self.rho_air * self.c_air * self.sd_m2)
        } else {
            Complex64::new(0.0, 0.0)
        };

        let z_mech = Complex64::new(self.r_ms_ns_per_m, w * self.m_ms_kg - k_tot / w) + z_rad;
        let z_elec_blocked = Complex64::new(self.re_ohm, w * le0);
        let z_elec = z_elec_blocked + Complex64::new(bl0 * bl0, 0.0) / z_mech;
        let i_per_v = Complex64::new(1.0, 0.0) / z_elec;
        let u_per_v = Complex64::new(bl0, 0.0) * i_per_v / z_mech;

        // Baffled piston far-field on-axis pressure p(r) = (j*w*rho*Sd / (2*pi*r)) * u * exp(-jkr)
        let k = w / self.c_air;
        let r = r_m.max(0.05);
        let p_per_v = Complex64::new(0.0, w * self.rho_air * self.sd_m2 / (2.0 * PI * r))
            * Complex64::from_polar(1.0, -k * r)
            * u_per_v;
        (z_elec, u_per_v, p_per_v)
    }

    /// 6.5-inch electro-dynamic woofer preset with realistic Klippel $Bl(x)$, $K_{ms}(x)$, and
    /// $L_e(x, i)$ nonlinear curves (aligned with $R_e = 5.6\ \Omega, Bl_0 = 7.4\text{ T}\cdot\text{m},
    /// f_s \approx 44\text{ Hz}$).
    pub fn woofer_6_5_inch_klippel() -> Self {
        Self {
            name: "6.5-inch Klippel nonlinear woofer".into(),
            re_ohm: 5.6,
            m_ms_kg: 0.0170,
            r_ms_ns_per_m: 1.1,
            sd_m2: 0.0132,
            // Symmetric magnetic overhang roll-off + mild coil-offset asymmetry b1
            bl_coeffs: vec![7.4, -18.0, -3.6e4, 0.0, -1.5e7],
            // Progressive spider stiffening at large excursion
            kms_coeffs: vec![1540.0, 1.2e4, 2.8e7, 0.0, 5.0e10],
            // Inductance rises inward into the pole piece (negative x) and saturates slightly with current
            le_x_coeffs: vec![0.60e-3, -0.025, -1.2],
            le_i_coeffs: [-0.015, -0.002],
            box_volume_m3: None,
            acoustic_loading: true,
            rho_air: 1.204,
            c_air: 343.0,
        }
    }

    /// 15 mm smartphone / wearable micro-speaker preset ($f_s \approx 650\text{ Hz}, S_d = 1.3\text{ cm}^2$).
    pub fn micro_speaker_15mm() -> Self {
        Self {
            name: "15 mm micro-speaker".into(),
            re_ohm: 7.2,
            m_ms_kg: 0.14e-3,
            r_ms_ns_per_m: 0.18,
            sd_m2: 1.3e-4,
            bl_coeffs: vec![0.75, -12.0, -4.5e5],
            kms_coeffs: vec![2400.0, 5.0e5, 8.0e9],
            le_x_coeffs: vec![0.045e-3, -0.012],
            le_i_coeffs: [0.0, 0.0],
            box_volume_m3: Some(1.0e-6), // 1 cm^3 back cavity
            acoustic_loading: true,
            rho_air: 1.204,
            c_air: 343.0,
        }
    }

    /// Smartphone Z-axis Linear Resonant Actuator (LRA) haptic motor preset
    /// ($f_s = 175\text{ Hz}$, $M_{ms} = 2.2\text{ g}$, $K_{ms} = 2660\text{ N/m}$, $Q_m \approx 20$).
    pub fn lra_haptic_175hz() -> Self {
        Self {
            name: "175 Hz Z-axis LRA haptic actuator".into(),
            re_ohm: 8.0,
            m_ms_kg: 2.2e-3,
            r_ms_ns_per_m: 0.12,
            sd_m2: 1.0e-4,
            bl_coeffs: vec![1.20, 0.0, -6.0e4],
            kms_coeffs: vec![2660.0, 0.0, 3.5e8],
            le_x_coeffs: vec![0.25e-3, -0.008],
            le_i_coeffs: [0.0, 0.0],
            box_volume_m3: None,
            acoustic_loading: false,
            rho_air: 1.204,
            c_air: 343.0,
        }
    }
}

/// Linearized small-signal Thiele–Small parameters of a transducer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThieleSmallSummary {
    /// Fundamental mechanical resonance frequency $f_s$ [Hz].
    pub fs_hz: f64,
    /// Mechanical quality factor $Q_{ms}$ [-].
    pub q_ms: f64,
    /// Electrical quality factor $Q_{es}$ [-].
    pub q_es: f64,
    /// Total quality factor $Q_{ts}$ [-].
    pub q_ts: f64,
    /// Total moving mass including radiation air mass [kg].
    pub m_tot_kg: f64,
    /// Total small-signal stiffness including box air stiffness [N/m].
    pub k_tot_n_per_m: f64,
    /// Equivalent compliance volume $V_{as}$ [m³].
    pub vas_m3: f64,
    /// Reference half-space efficiency $\eta_0$ [-].
    pub eta0: f64,
    /// Reference 1 W / 1 m half-space sensitivity [dB SPL].
    pub sensitivity_db_1w_1m: f64,
}

/// Time-domain simulation output of a nonlinear Klippel transducer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransducerSimResult {
    pub fs_hz: f64,
    pub mic_distance_m: f64,
    pub time_s: Vec<f64>,
    pub voltage_v: Vec<f64>,
    pub current_a: Vec<f64>,
    pub displacement_m: Vec<f64>,
    pub velocity_mps: Vec<f64>,
    pub acceleration_mps2: Vec<f64>,
    /// Far-field on-axis acoustic pressure $p(t)$ at `mic_distance_m` [Pa].
    pub pressure_pa: Vec<f64>,
    /// Peak absolute diaphragm excursion [m].
    pub peak_excursion_m: f64,
    /// Peak absolute proof-mass / diaphragm acceleration [m/s²].
    pub peak_accel_mps2: f64,
}

/// Integrates the nonlinear 2-way coupled Klippel transducer ODEs using 4th-order Runge–Kutta
/// over the input voltage sequence `voltage_v` sampled at `fs_hz` [Hz].
pub fn simulate_transducer(
    drv: &KlippelTransducer,
    voltage_v: &[f64],
    fs_hz: f64,
    mic_distance_m: f64,
    substeps: usize,
) -> Result<TransducerSimResult, String> {
    if voltage_v.len() < 4 || !(fs_hz > 0.0) {
        return Err("voltage_v needs >= 4 samples and fs_hz > 0".into());
    }
    let n = voltage_v.len();
    let dt = 1.0 / fs_hz;
    let sub = substeps.max(2);
    let h = dt / sub as f64;

    let m_ar = drv.radiation_air_mass_kg();
    let r_a1 = (128.0 / (9.0 * PI * PI)) * drv.rho_air * drv.c_air * drv.sd_m2;
    let k_box = drv.box_stiffness_n_per_m();
    let p_coeff = drv.rho_air * drv.sd_m2 / (2.0 * PI * mic_distance_m.max(0.05));

    // State y = [x, u, i, v_r]
    let deriv = |y: [f64; 4], v_in: f64| -> ([f64; 4], f64) {
        let [x, u, i, vr] = y;
        let bl = drv.bl(x);
        let (_, dle_dx, l_inc) = drv.inductance_terms(x, i);
        let fk = drv.restoring_force(x) + k_box * x;
        let f_rad = if drv.acoustic_loading { r_a1 * (u - vr) } else { 0.0 };
        let f_em = bl * i + 0.5 * i * i * dle_dx;
        let acc = (f_em - drv.r_ms_ns_per_m * u - fk - f_rad) / drv.m_ms_kg.max(1e-12);
        let di_dt = (v_in - drv.re_ohm * i - (bl + i * dle_dx) * u) / l_inc;
        let dvr_dt = if drv.acoustic_loading && m_ar > 1e-18 {
            f_rad / m_ar
        } else {
            0.0
        };
        ([u, acc, di_dt, dvr_dt], acc)
    };

    let mut y = [0.0_f64; 4];
    let mut time_s = Vec::with_capacity(n);
    let mut current_a = Vec::with_capacity(n);
    let mut displacement_m = Vec::with_capacity(n);
    let mut velocity_mps = Vec::with_capacity(n);
    let mut acceleration_mps2 = Vec::with_capacity(n);
    let mut pressure_pa = Vec::with_capacity(n);
    let mut peak_excursion_m = 0.0_f64;
    let mut peak_accel_mps2 = 0.0_f64;

    for k in 0..n {
        let v0 = voltage_v[k];
        let v1 = if k + 1 < n { voltage_v[k + 1] } else { v0 };
        let (_, acc_now) = deriv(y, v0);
        time_s.push(k as f64 * dt);
        displacement_m.push(y[0]);
        velocity_mps.push(y[1]);
        current_a.push(y[2]);
        acceleration_mps2.push(acc_now);
        pressure_pa.push(p_coeff * acc_now);
        peak_excursion_m = peak_excursion_m.max(y[0].abs());
        peak_accel_mps2 = peak_accel_mps2.max(acc_now.abs());

        if k + 1 < n {
            for s in 0..sub {
                let frac0 = s as f64 / sub as f64;
                let fracm = (s as f64 + 0.5) / sub as f64;
                let frac1 = (s as f64 + 1.0) / sub as f64;
                let va = v0 + (v1 - v0) * frac0;
                let vm = v0 + (v1 - v0) * fracm;
                let vb = v0 + (v1 - v0) * frac1;

                let (k1, _) = deriv(y, va);
                let y2 = [
                    y[0] + 0.5 * h * k1[0],
                    y[1] + 0.5 * h * k1[1],
                    y[2] + 0.5 * h * k1[2],
                    y[3] + 0.5 * h * k1[3],
                ];
                let (k2, _) = deriv(y2, vm);
                let y3 = [
                    y[0] + 0.5 * h * k2[0],
                    y[1] + 0.5 * h * k2[1],
                    y[2] + 0.5 * h * k2[2],
                    y[3] + 0.5 * h * k2[3],
                ];
                let (k3, _) = deriv(y3, vm);
                let y4 = [
                    y[0] + h * k3[0],
                    y[1] + h * k3[1],
                    y[2] + h * k3[2],
                    y[3] + h * k3[3],
                ];
                let (k4, _) = deriv(y4, vb);
                for d in 0..4 {
                    y[d] += (h / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
                }
            }
        }
    }

    Ok(TransducerSimResult {
        fs_hz,
        mic_distance_m,
        time_s,
        voltage_v: voltage_v.to_vec(),
        current_a,
        displacement_m,
        velocity_mps,
        acceleration_mps2,
        pressure_pa,
        peak_excursion_m,
        peak_accel_mps2,
    })
}

/// Helper: extract peak spectral magnitude around target frequency `f_target` using Hann-windowed DFT.
fn tone_amplitude_at(samples: &[f64], fs_hz: f64, f_target: f64) -> f64 {
    let n = samples.len();
    if n < 8 || f_target <= 0.0 || f_target >= 0.5 * fs_hz {
        return 0.0;
    }
    let (mut c_sum, mut s_sum, mut w_sum) = (0.0, 0.0, 0.0);
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos());
        let ang = 2.0 * PI * f_target * (i as f64) / fs_hz;
        c_sum += w * x * ang.cos();
        s_sum += w * x * ang.sin();
        w_sum += w;
    }
    2.0 * c_sum.hypot(s_sum) / w_sum.max(1e-18)
}

/// Total Harmonic Distortion (THD) breakdown of a steady-state tone response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThdResult {
    pub fundamental_hz: f64,
    /// Peak amplitude of fundamental $H_1$ (same unit as analyzed signal).
    pub fundamental_amp: f64,
    /// Harmonic amplitudes $[H_2, H_3, \dots, H_K]$.
    pub harmonic_amps: Vec<f64>,
    /// 2nd-order harmonic distortion ratio $H_2 / H_1$ [-].
    pub hd2_ratio: f64,
    /// 3rd-order harmonic distortion ratio $H_3 / H_1$ [-].
    pub hd3_ratio: f64,
    /// Total harmonic distortion ratio $\sqrt{\sum_{k \ge 2} H_k^2} / H_1$ [-].
    pub thd_ratio: f64,
    /// Total harmonic distortion in percent (`100 * thd_ratio`) [%].
    pub thd_percent: f64,
}

/// Computes THD and individual harmonics ($H_2 \dots H_K$) of a steady-state signal `samples`
/// sampled at `fs_hz` for fundamental frequency `f0_hz`.
pub fn compute_thd(samples: &[f64], fs_hz: f64, f0_hz: f64, max_order: usize) -> ThdResult {
    let h1 = tone_amplitude_at(samples, fs_hz, f0_hz).max(1e-18);
    let k_max = max_order.max(3);
    let mut harmonic_amps = Vec::with_capacity(k_max - 1);
    let mut sum_sq = 0.0;
    for k in 2..=k_max {
        let fk = f0_hz * k as f64;
        let hk = if fk < 0.48 * fs_hz {
            tone_amplitude_at(samples, fs_hz, fk)
        } else {
            0.0
        };
        harmonic_amps.push(hk);
        sum_sq += hk * hk;
    }
    let hd2_ratio = harmonic_amps.first().copied().unwrap_or(0.0) / h1;
    let hd3_ratio = harmonic_amps.get(1).copied().unwrap_or(0.0) / h1;
    let thd_ratio = sum_sq.sqrt() / h1;
    ThdResult {
        fundamental_hz: f0_hz,
        fundamental_amp: h1,
        harmonic_amps,
        hd2_ratio,
        hd3_ratio,
        thd_ratio,
        thd_percent: 100.0 * thd_ratio,
    }
}

/// Two-tone Intermodulation Distortion (IMD) result (SMPTE / IEC modulation sidebands around $f_2$).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwoToneImdResult {
    pub f1_hz: f64,
    pub f2_hz: f64,
    /// Carrier amplitude at $f_2$.
    pub carrier_f2_amp: f64,
    /// Lower/upper 2nd-order sidebands $|H(f_2 - f_1)|, |H(f_2 + f_1)|$.
    pub sb_2nd_amps: [f64; 2],
    /// Lower/upper 3rd-order sidebands $|H(f_2 - 2 f_1)|, |H(f_2 + 2 f_1)|$.
    pub sb_3rd_amps: [f64; 2],
    /// 2nd-order IMD ratio $\sqrt{H_{f_2-f_1}^2 + H_{f_2+f_1}^2} / H_{f_2}$ [-].
    pub imd2_ratio: f64,
    /// 3rd-order IMD ratio $\sqrt{H_{f_2-2f_1}^2 + H_{f_2+2f_1}^2} / H_{f_2}$ [-].
    pub imd3_ratio: f64,
    /// Total IMD ratio [-].
    pub imd_total_ratio: f64,
    /// Total IMD [%].
    pub imd_total_percent: f64,
}

/// Drives the transducer with a two-tone signal $v(t) = V_1 \sin(2\pi f_1 t) + V_2 \sin(2\pi f_2 t)$
/// ($f_1 < f_2$, e.g. 60 Hz bass + 600 Hz midrange) and computes 2nd- and 3rd-order intermodulation
/// distortion on the steady-state radiated acoustic pressure.
pub fn compute_two_tone_imd(
    drv: &KlippelTransducer,
    f1_hz: f64,
    v1_peak: f64,
    f2_hz: f64,
    v2_peak: f64,
    fs_hz: f64,
    duration_s: f64,
    mic_distance_m: f64,
) -> Result<TwoToneImdResult, String> {
    if !(f1_hz > 0.0 && f2_hz > 2.5 * f1_hz && duration_s > 0.0) {
        return Err("two-tone IMD requires 0 < f1_hz and f2_hz > 2.5 * f1_hz".into());
    }
    let n = (duration_s * fs_hz).round() as usize;
    let voltage_v: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs_hz;
            v1_peak * (2.0 * PI * f1_hz * t).sin() + v2_peak * (2.0 * PI * f2_hz * t).sin()
        })
        .collect();
    let sim = simulate_transducer(drv, &voltage_v, fs_hz, mic_distance_m, 4)?;
    // Analyze second half (steady state after start-up transient)
    let steady = &sim.pressure_pa[n / 2..];
    let c2 = tone_amplitude_at(steady, fs_hz, f2_hz).max(1e-18);
    let sb2_lo = tone_amplitude_at(steady, fs_hz, f2_hz - f1_hz);
    let sb2_hi = tone_amplitude_at(steady, fs_hz, f2_hz + f1_hz);
    let sb3_lo = tone_amplitude_at(steady, fs_hz, f2_hz - 2.0 * f1_hz);
    let sb3_hi = tone_amplitude_at(steady, fs_hz, f2_hz + 2.0 * f1_hz);
    let imd2_ratio = sb2_lo.hypot(sb2_hi) / c2;
    let imd3_ratio = sb3_lo.hypot(sb3_hi) / c2;
    let imd_total_ratio = imd2_ratio.hypot(imd3_ratio);
    Ok(TwoToneImdResult {
        f1_hz,
        f2_hz,
        carrier_f2_amp: c2,
        sb_2nd_amps: [sb2_lo, sb2_hi],
        sb_3rd_amps: [sb3_lo, sb3_hi],
        imd2_ratio,
        imd3_ratio,
        imd_total_ratio,
        imd_total_percent: 100.0 * imd_total_ratio,
    })
}

/// Polar directivity response of a baffled circular piston at frequency `freq_hz`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolarDirectivityResult {
    pub freq_hz: f64,
    pub ka: f64,
    /// Polar angles $\theta \in [0, \pi/2]$ [deg].
    pub angles_deg: Vec<f64>,
    /// Linear directivity magnitude $|D(\theta)| = |2 J_1(k a \sin\theta) / (k a \sin\theta)|$ [-].
    pub magnitude: Vec<f64>,
    /// Relative level $20 \log_{10} |D(\theta)|$ [dB re on-axis].
    pub level_db: Vec<f64>,
    /// Directivity factor $Q = 2 / \int_0^{\pi/2} |D(\theta)|^2 \sin\theta\, d\theta$ [-] (half-space).
    pub directivity_factor_q: f64,
    /// Directivity index $\text{DI} = 10 \log_{10}(Q)$ [dB].
    pub directivity_index_db: f64,
    /// Total $-6\text{ dB}$ beamwidth $2 \theta_{-6\text{ dB}}$ [deg] (`180.0` if omnidirectional in half-space).
    pub beamwidth_6db_deg: f64,
}

/// Computes exact baffled circular piston directivity $D(\theta, f) = 2 J_1(k a \sin\theta) / (k a \sin\theta)$
/// over $\theta \in [0^\circ, 90^\circ]$.
pub fn baffled_piston_directivity(
    piston_radius_m: f64,
    freq_hz: f64,
    c_air: f64,
    n_angles: usize,
) -> PolarDirectivityResult {
    let na = n_angles.max(19);
    let ka = 2.0 * PI * freq_hz.max(0.0) * piston_radius_m.max(1e-9) / c_air.max(1.0);
    let mut angles_deg = Vec::with_capacity(na);
    let mut magnitude = Vec::with_capacity(na);
    let mut level_db = Vec::with_capacity(na);

    let eval_d = |th: f64| -> f64 {
        let x = ka * th.sin();
        if x.abs() < 1e-8 {
            1.0 - x * x / 8.0
        } else {
            (2.0 * j1(x) / x).abs()
        }
    };

    let mut beam_half_deg = 90.0_f64;
    let mut found_6db = false;
    for i in 0..na {
        let deg = 90.0 * i as f64 / (na - 1) as f64;
        let th = deg.to_radians();
        let d = eval_d(th);
        let db = 20.0 * d.max(1e-6).log10();
        if !found_6db && db <= -6.0 && i > 0 {
            let prev_db: f64 = level_db[i - 1];
            let prev_deg: f64 = angles_deg[i - 1];
            let frac = ((-6.0 - prev_db) / (db - prev_db).min(-1e-12_f64)).clamp(0.0, 1.0);
            beam_half_deg = prev_deg + frac * (deg - prev_deg);
            found_6db = true;
        }
        angles_deg.push(deg);
        magnitude.push(d);
        level_db.push(db);
    }

    // Half-space directivity factor Q = 1 / integral_0^{pi/2} |D(theta)|^2 sin(theta) dtheta
    // (normalized so Q = 1 for omnidirectional hemisphere; full-sphere Q_full = 2 * Q_hemi).
    let n_int = 180usize;
    let dth = 0.5 * PI / n_int as f64;
    let mut integ = 0.0;
    for i in 0..n_int {
        let th = (i as f64 + 0.5) * dth;
        let d = eval_d(th);
        integ += d * d * th.sin() * dth;
    }
    let q_hemi = 1.0 / integ.max(1e-12);
    PolarDirectivityResult {
        freq_hz,
        ka,
        angles_deg,
        magnitude,
        level_db,
        directivity_factor_q: q_hemi,
        directivity_index_db: 10.0 * q_hemi.log10(),
        beamwidth_6db_deg: 2.0 * beam_half_deg,
    }
}

/// Crisp tactile envelope metrics for a pulsed LRA haptic actuator burst.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HapticBurstMetrics {
    /// Peak proof-mass acceleration [g] ($1\ g = 9.80665\text{ m/s}^2$).
    pub peak_accel_g: f64,
    /// Peak-to-peak displacement [m].
    pub peak_to_peak_disp_m: f64,
    /// Time from burst start to reach 90% of peak acceleration envelope [s].
    pub rise_time_90_s: f64,
    /// Time from burst drive-off to decay below 10% of peak acceleration envelope [s].
    pub fall_time_10_s: f64,
}

/// Evaluates tactile rise time, braking fall time, and peak acceleration [g] of an LRA burst.
pub fn haptic_burst_metrics(
    sim: &TransducerSimResult,
    t_burst_start_s: f64,
    t_drive_end_s: f64,
) -> HapticBurstMetrics {
    const G0: f64 = 9.80665;
    let n = sim.acceleration_mps2.len();
    if n < 4 {
        return HapticBurstMetrics {
            peak_accel_g: 0.0,
            peak_to_peak_disp_m: 0.0,
            rise_time_90_s: 0.0,
            fall_time_10_s: 0.0,
        };
    }
    // Sliding half-period RMS/peak envelope of |a(t)|
    let win = ((sim.fs_hz / 250.0).round() as usize).clamp(3, n / 4);
    let mut env = vec![0.0_f64; n];
    for i in 0..n {
        let lo = i.saturating_sub(win / 2);
        let hi = (i + win / 2 + 1).min(n);
        let mut mx = 0.0_f64;
        for &a in &sim.acceleration_mps2[lo..hi] {
            mx = mx.max(a.abs());
        }
        env[i] = mx;
    }
    let peak_a = env.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    let x_min = sim.displacement_m.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = sim.displacement_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut t_90 = t_drive_end_s;
    for (i, &e) in env.iter().enumerate() {
        let t = sim.time_s[i];
        if t >= t_burst_start_s && e >= 0.90 * peak_a {
            t_90 = t;
            break;
        }
    }
    let mut t_10 = *sim.time_s.last().unwrap_or(&t_drive_end_s);
    for (i, &e) in env.iter().enumerate() {
        let t = sim.time_s[i];
        if t >= t_drive_end_s && e <= 0.10 * peak_a {
            t_10 = t;
            break;
        }
    }

    HapticBurstMetrics {
        peak_accel_g: peak_a / G0,
        peak_to_peak_disp_m: (x_max - x_min).max(0.0),
        rise_time_90_s: (t_90 - t_burst_start_s).max(0.0),
        fall_time_10_s: (t_10 - t_drive_end_s).max(0.0),
    }
}

/// Complete psychoacoustic & binaural audio rendering report for a transducer simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransducerPsychoacoustics {
    /// Equivalent A-weighted sound level $L_{A\text{eq}}$ [dB(A)].
    pub laeq_dba: f64,
    /// Unweighted RMS SPL [dB SPL].
    pub spl_db: f64,
    /// Stationary ISO 532-1 Zwicker loudness (sone, phon, specific loudness).
    pub loudness: LoudnessResult,
    /// Psychoacoustic sharpness [acum].
    pub sharpness_acum: f64,
    /// Psychoacoustic roughness [asper].
    pub roughness_asper: f64,
    /// ECMA-74 / Aures tonality result.
    pub tonality: TonalityResult,
    /// Binaural stereo left/right waveforms rendered at `(azimuth_deg, elevation_deg)`.
    pub binaural_left: Vec<f64>,
    pub binaural_right: Vec<f64>,
    /// 16-bit PCM stereo WAV bytes ready to save or play.
    pub wav_bytes: Vec<u8>,
}

/// Evaluates ISO 532-1 loudness, sharpness, roughness, tonality, and binaural stereo WAV rendering
/// for a simulated transducer pressure waveform via [`crate::psychoacoustics`].
pub fn analyze_transducer_psychoacoustics(
    sim: &TransducerSimResult,
    azimuth_deg: f64,
    elevation_deg: f64,
) -> Result<TransducerPsychoacoustics, String> {
    let p = &sim.pressure_pa;
    let fs = sim.fs_hz;
    if p.len() < 16 {
        return Err("pressure waveform too short for psychoacoustic analysis".into());
    }
    // Sanity check rfft availability for spectral metrics
    let _spec = rfft(p);
    let p_rms = (p.iter().map(|v| v * v).sum::<f64>() / p.len() as f64).sqrt();
    let spl_db = pa_to_db_spl(p_rms);
    let laeq_dba = equivalent_level(p, fs, Weighting::A);
    let loudness = zwicker_loudness(p, fs, FieldType::Free);
    let sharpness_acum = sharpness(p, fs, FieldType::Free);
    let roughness_asper = roughness(p, fs);
    let tonality = analyze_tonality(p, fs);

    let r = sim.mic_distance_m.max(0.1);
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let src = [r * el.cos() * az.cos(), r * el.cos() * az.sin(), r * el.sin()];
    let src_traj = vec![src; p.len()];
    let poses = vec![ListenerPose::default(); p.len()];
    let (binaural_left, binaural_right) = render_binaural_moving_source(
        p,
        fs,
        &src_traj,
        &poses,
        &HrtfModel::default(),
        Some(AirProperties::default()),
    )?;
    let wav_bytes = write_stereo_wav(&binaural_left, &binaural_right, fs.round() as u32);

    Ok(TransducerPsychoacoustics {
        laeq_dba,
        spl_db,
        loudness,
        sharpness_acum,
        roughness_asper,
        tonality,
        binaural_left,
        binaural_right,
        wav_bytes,
    })
}
