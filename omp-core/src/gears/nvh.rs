//! Coupled gear-mesh + electromagnetic harmonic NVH, structural modal FRF, Rayleigh acoustic
//! radiation, Campbell / order-tracking waterfall generator, and psychoacoustic sound-quality link.
//!
//! # Governing equations (SI units)
//!
//! 1. **Harmonic excitation forces**:
//!    - Gear mesh whine at orders $o_h = h \cdot z_1$ ($h = 1, 2, \dots$) with dynamic mesh force
//!      amplitude $F_{\text{gear}, h} = \bar{k}_m \cdot \text{STE}_h$ [N] from
//!      [`super::involute::MeshCycleResult`].
//!    - Electromagnetic stator radial/tangential force orders (e.g. $2 p$, $6 p$, slot harmonics)
//!      and optional PWM carrier sidebands $f_{\text{sw}} \pm n f_e$.
//!
//! 2. **Structural housing modal FRF**:
//!    ```text
//!    H(omega) = sum_r (phi_r^2) / (m_r * (omega_r^2 - omega^2 + j * 2 * zeta_r * omega_r * omega))
//!    v_n(omega) = j * omega * H(omega) * F(omega)    [m/s]
//!    ```
//!
//! 3. **Rayleigh baffled-surface acoustic radiation**:
//!    Using the circular-piston radiation resistance $R_1(2 k a_{\text{eq}})$ from
//!    [`crate::acoustics1d::special::piston_impedance`] with equivalent radius
//!    $a_{\text{eq}} = \sqrt{S_{\text{rad}} / \pi}$:
//!    ```text
//!    W_rad(f) = 0.5 * rho_0 * c_0 * S_rad * R_1(2 * k * a_eq) * |v_n(f)|^2   [W]
//!    p_rms(f) = sqrt(rho_0 * c_0 * W_rad(f) / (2 * pi * r^2))                [Pa]
//!    ```
//!    (hemispherical spreading at distance $r$ [m]), A-weighted with
//!    [`crate::psychoacoustics::weighting_db`].
//!
//! 4. **Run-up synthesis, order tracking, and psychoacoustics**:
//!    Synthesizes the instantaneous pressure time history $p(t)$ across a linear RPM ramp and
//!    evaluates [`crate::psychoacoustics::order_tracking`], [`crate::psychoacoustics::zwicker_loudness`],
//!    [`crate::psychoacoustics::sharpness`], [`crate::psychoacoustics::roughness`], and
//!    [`crate::psychoacoustics::analyze_tonality`].

use super::involute::{InvoluteGearPair, MeshCycleResult, MicroGeometry, solve_mesh_cycle};
use crate::acoustics1d::special::piston_impedance;
use crate::model::{Component, Project};
use crate::params::P;
use crate::psychoacoustics::{
    FieldType, LoudnessResult, OrderTrackingResult, TonalityResult, Weighting, analyze_tonality, order_tracking,
    pa_to_db_spl, roughness, sharpness, weighting_db, zwicker_loudness,
};
use crate::result::{Curve, CurveDomain};
use crate::run::CaseResult;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// One structural vibration mode of the electric-drive / gearbox housing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HousingMode {
    /// Undamped natural frequency $f_r$ [Hz].
    pub freq_hz: f64,
    /// Modal damping ratio $\zeta_r$ [-] (typically `0.015`–`0.04` for cast aluminium housings).
    pub damping_ratio: f64,
    /// Generalized modal mass $m_r$ [kg].
    pub modal_mass_kg: f64,
    /// Dimensionless excitation-to-radiating-surface mode shape product $\phi_{\text{in}}\phi_{\text{out}}$ [-].
    pub participation: f64,
}

/// One harmonic order excitation (gear mesh or electromagnetic) proportional to shaft speed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderExcitation {
    /// Mechanical shaft order (e.g. `z1` for fundamental gear mesh, `2 * pole_pairs` for EM radial wave).
    pub order: f64,
    /// Peak dynamic force amplitude [N] at reference torque.
    pub force_amplitude_n: f64,
    /// Initial phase [rad].
    pub phase_rad: f64,
}

/// Optional fixed-carrier PWM sideband tone excitation at $f_{\text{sw}} + k f_e$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PwmSidebandExcitation {
    /// Inverter PWM switching frequency $f_{\text{sw}}$ [Hz].
    pub f_sw_hz: f64,
    /// Motor pole pairs $p$ ($f_e = p \cdot \text{RPM}/60$).
    pub pole_pairs: u32,
    /// Peak force amplitude at sidebands $f_{\text{sw}} \pm 2 f_e$ [N].
    pub sideband_force_n: f64,
}

/// Structural-acoustic housing model for e-drive NVH radiation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdriveHousingAcousticModel {
    /// Structural modes contributing to housing radiation.
    pub modes: Vec<HousingMode>,
    /// Effective radiating housing surface area $S_{\text{rad}}$ [m²].
    pub radiating_area_m2: f64,
    /// Microphone observation distance $r$ [m] (e.g. `1.0` m).
    pub mic_distance_m: f64,
    /// Air density $\rho_0$ [kg/m³] (default `1.204`).
    pub rho_air: f64,
    /// Speed of sound $c_0$ [m/s] (default `343.0`).
    pub c_air: f64,
}

impl Default for EdriveHousingAcousticModel {
    /// Representative cast-aluminium 3-in-1 EV electric-drive housing (stator + reducer casing).
    fn default() -> Self {
        Self {
            modes: vec![
                HousingMode { freq_hz: 720.0, damping_ratio: 0.025, modal_mass_kg: 14.0, participation: 0.70 },
                HousingMode { freq_hz: 1480.0, damping_ratio: 0.022, modal_mass_kg: 9.5, participation: 0.85 },
                HousingMode { freq_hz: 2650.0, damping_ratio: 0.020, modal_mass_kg: 7.0, participation: 0.65 },
                HousingMode { freq_hz: 4100.0, damping_ratio: 0.018, modal_mass_kg: 5.5, participation: 0.50 },
            ],
            radiating_area_m2: 0.24,
            mic_distance_m: 1.0,
            rho_air: 1.204,
            c_air: 343.0,
        }
    }
}

impl EdriveHousingAcousticModel {
    /// Complex structural receptance FRF $H(f) = X(f) / F(f)$ [m/N].
    pub fn receptance(&self, freq_hz: f64) -> Complex64 {
        let w = 2.0 * PI * freq_hz.max(0.0);
        let mut h = Complex64::new(0.0, 0.0);
        for m in &self.modes {
            let wr = 2.0 * PI * m.freq_hz.max(1.0);
            let denom = Complex64::new(wr * wr - w * w, 2.0 * m.damping_ratio.max(1e-4) * wr * w);
            h += Complex64::new(m.participation / m.modal_mass_kg.max(1e-6), 0.0) / denom;
        }
        h
    }

    /// Complex structural mobility $Y(f) = V(f) / F(f) = j \omega H(f)$ [(m/s)/N].
    pub fn mobility(&self, freq_hz: f64) -> Complex64 {
        let w = 2.0 * PI * freq_hz.max(0.0);
        Complex64::new(0.0, w) * self.receptance(freq_hz)
    }

    /// Radiated sound power $W_{\text{rad}}$ [W], unweighted far-field RMS pressure $p_{\text{rms}}$ [Pa],
    /// and A-weighted SPL [dB(A)] for a harmonic force peak amplitude `force_peak_n` [N] at `freq_hz` [Hz].
    pub fn radiate_tone(&self, freq_hz: f64, force_peak_n: f64) -> (f64, f64, f64) {
        if freq_hz <= 0.0 || force_peak_n <= 0.0 {
            return (0.0, 0.0, -120.0);
        }
        let v_peak = self.mobility(freq_hz).norm() * force_peak_n;
        let k = 2.0 * PI * freq_hz / self.c_air;
        let a_eq = (self.radiating_area_m2 / PI).sqrt();
        let (r1, _x1) = piston_impedance(2.0 * k * a_eq);
        let sigma_rad = r1.max(0.0);
        let w_rad = 0.5 * self.rho_air * self.c_air * self.radiating_area_m2 * sigma_rad * v_peak * v_peak;
        let r = self.mic_distance_m.max(0.05);
        let p_rms = (self.rho_air * self.c_air * w_rad / (2.0 * PI * r * r)).max(0.0).sqrt();
        let spl_a = pa_to_db_spl(p_rms) + weighting_db(freq_hz, Weighting::A);
        (w_rad, p_rms, spl_a)
    }
}

/// Converts a solved [`MeshCycleResult`] into dynamic gear-mesh harmonic force orders
/// $F_h = \bar{k}_m \cdot \text{STE}_h$ at orders $z_1, 2 z_1, \dots, n_{\text{harm}} z_1$.
pub fn gear_mesh_order_excitations(mesh: &MeshCycleResult, z1: u32, n_harmonics: usize) -> Vec<OrderExcitation> {
    let n = n_harmonics.min(mesh.ste_harmonics_m.len());
    (0..n)
        .map(|idx| {
            let h = (idx + 1) as f64;
            OrderExcitation {
                order: h * z1 as f64,
                force_amplitude_n: mesh.mean_stiffness_n_per_m * mesh.ste_harmonics_m[idx],
                phase_rad: 0.35 * h,
            }
        })
        .collect()
}

/// Campbell diagram & psychoacoustic summary of an electric-drive run-up.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdriveNvhCampbellResult {
    /// Swept shaft speeds [rpm].
    pub rpm_axis: Vec<f64>,
    /// Tracked mechanical orders.
    pub orders: Vec<f64>,
    /// A-weighted SPL [dB(A)] per order across speed, indexed `[rpm_idx][order_idx]`.
    pub order_spl_dba: Vec<Vec<f64>>,
    /// Total A-weighted SPL [dB(A)] across speed (summed over all orders + PWM sidebands).
    pub overall_spl_dba: Vec<f64>,
    /// Total radiated acoustic power [W] across speed.
    pub overall_power_w: Vec<f64>,
    /// Peak overall A-weighted SPL across the run-up [dB(A)] and the RPM where it occurs.
    pub peak_spl_dba: f64,
    pub peak_spl_rpm: f64,
    /// Synthesized run-up acoustic pressure waveform [Pa] at sample rate `fs_hz`.
    pub pressure_pa: Vec<f64>,
    pub fs_hz: f64,
    /// Tachometric order-tracking waterfall from [`crate::psychoacoustics::order_tracking`].
    pub order_tracking: OrderTrackingResult,
    /// Stationary Zwicker loudness (ISO 532-1) of the peak-speed window.
    pub loudness: LoudnessResult,
    /// Psychoacoustic sharpness [acum] (DIN 45692).
    pub sharpness_acum: f64,
    /// Psychoacoustic roughness [asper] (Daniel & Weber).
    pub roughness_asper: f64,
    /// Tonality analysis (ECMA-74 TNR/PR & Aures tonality).
    pub tonality: TonalityResult,
}

/// Generates a full Campbell / order-tracking NVH waterfall and psychoacoustic sound-quality report
/// across a speed run-up from `rpm_start` to `rpm_end` over `duration_s` seconds.
pub fn compute_edrive_nvh_campbell(
    housing: &EdriveHousingAcousticModel,
    orders: &[OrderExcitation],
    pwm: Option<PwmSidebandExcitation>,
    rpm_start: f64,
    rpm_end: f64,
    n_rpm: usize,
    duration_s: f64,
    fs_hz: f64,
) -> Result<EdriveNvhCampbellResult, String> {
    if orders.is_empty() {
        return Err("at least one order excitation is required".into());
    }
    if !(rpm_start >= 0.0 && rpm_end > rpm_start && duration_s > 0.0 && fs_hz >= 4000.0) {
        return Err("invalid run-up speed range, duration_s, or fs_hz (need >= 4000 Hz)".into());
    }

    let nr = n_rpm.max(5);
    let rpm_axis: Vec<f64> = (0..nr).map(|i| rpm_start + (rpm_end - rpm_start) * i as f64 / (nr - 1) as f64).collect();
    let order_list: Vec<f64> = orders.iter().map(|o| o.order).collect();

    let mut order_spl_dba = vec![vec![-120.0; orders.len()]; nr];
    let mut overall_spl_dba = vec![-120.0; nr];
    let mut overall_power_w = vec![0.0; nr];
    let mut peak_spl_dba = -120.0_f64;
    let mut peak_spl_rpm = rpm_start;

    for (ir, &rpm) in rpm_axis.iter().enumerate() {
        let mut p_sq_a_total = 0.0;
        let mut w_total = 0.0;
        for (io, exc) in orders.iter().enumerate() {
            let f = exc.order * rpm / 60.0;
            let (w_rad, p_rms, spl_a) = housing.radiate_tone(f, exc.force_amplitude_n);
            order_spl_dba[ir][io] = spl_a;
            w_total += w_rad;
            let p_a = p_rms * 10.0_f64.powf(weighting_db(f, Weighting::A) / 20.0);
            p_sq_a_total += p_a * p_a;
        }
        if let Some(p) = pwm {
            let fe = (p.pole_pairs as f64) * rpm / 60.0;
            for sign in [-2.0, 2.0] {
                let f_sb = (p.f_sw_hz + sign * fe).max(1.0);
                let (w_rad, p_rms, _) = housing.radiate_tone(f_sb, p.sideband_force_n);
                w_total += w_rad;
                let p_a = p_rms * 10.0_f64.powf(weighting_db(f_sb, Weighting::A) / 20.0);
                p_sq_a_total += p_a * p_a;
            }
        }
        overall_power_w[ir] = w_total;
        let spl_tot = pa_to_db_spl(p_sq_a_total.sqrt());
        overall_spl_dba[ir] = spl_tot;
        if spl_tot > peak_spl_dba {
            peak_spl_dba = spl_tot;
            peak_spl_rpm = rpm;
        }
    }

    // Synthesize run-up pressure waveform p(t) for order tracking and psychoacoustics
    let n_samp = (duration_s * fs_hz).round() as usize;
    let n_samp = n_samp.clamp(1024, 200_000);
    let dt = 1.0 / fs_hz;
    let mut pressure_pa = vec![0.0; n_samp];
    let mut rpm_of_t = vec![0.0; n_samp];
    let mut theta_shaft = 0.0;
    let mut pwm_phase = 0.0;

    for i in 0..n_samp {
        let frac = i as f64 / (n_samp - 1).max(1) as f64;
        let rpm = rpm_start + (rpm_end - rpm_start) * frac;
        rpm_of_t[i] = rpm;
        let omega_shaft = 2.0 * PI * rpm / 60.0;
        let mut p_inst = 0.0;

        for exc in orders {
            let f = exc.order * rpm / 60.0;
            if f < 0.45 * fs_hz {
                let (_, p_rms, _) = housing.radiate_tone(f, exc.force_amplitude_n);
                p_inst += (2.0_f64).sqrt() * p_rms * (exc.order * theta_shaft + exc.phase_rad).sin();
            }
        }
        if let Some(p) = pwm {
            let fe = (p.pole_pairs as f64) * rpm / 60.0;
            for &mult in &[-2.0, 2.0] {
                let f_sb = (p.f_sw_hz + mult * fe).max(1.0);
                if f_sb < 0.45 * fs_hz {
                    let (_, p_rms, _) = housing.radiate_tone(f_sb, p.sideband_force_n);
                    let ph = pwm_phase + mult * (p.pole_pairs as f64) * theta_shaft;
                    p_inst += (2.0_f64).sqrt() * p_rms * ph.sin();
                }
            }
            pwm_phase += 2.0 * PI * p.f_sw_hz * dt;
        }
        pressure_pa[i] = p_inst;
        theta_shaft += omega_shaft * dt;
    }

    let max_order = order_list.iter().copied().fold(8.0_f64, f64::max);
    let spr = ((max_order * 3.0).ceil() as usize).clamp(32, 256).next_power_of_two();
    let ot = order_tracking(&pressure_pa, fs_hz, &rpm_of_t, &order_list, spr, 4)?;

    let loudness = zwicker_loudness(&pressure_pa, fs_hz, FieldType::Free);
    let sharpness_acum = sharpness(&pressure_pa, fs_hz, FieldType::Free);
    let roughness_asper = roughness(&pressure_pa, fs_hz);
    let tonality = analyze_tonality(&pressure_pa, fs_hz);

    Ok(EdriveNvhCampbellResult {
        rpm_axis,
        orders: order_list,
        order_spl_dba,
        overall_spl_dba,
        overall_power_w,
        peak_spl_dba,
        peak_spl_rpm,
        pressure_pa,
        fs_hz,
        order_tracking: ot,
        loudness,
        sharpness_acum,
        roughness_asper,
        tonality,
    })
}

/// Optional user overrides for gear NVH evaluation from a project or standalone parameters.
#[derive(Clone, Debug, Default)]
pub struct GearNvhOverrides {
    pub z1: Option<u32>,
    pub z2: Option<u32>,
    pub module_n_m: Option<f64>,
    pub pressure_angle_deg: Option<f64>,
    pub helix_angle_deg: Option<f64>,
    pub face_width_m: Option<f64>,
    pub pinion_rpm: Option<f64>,
    pub torque_nm: Option<f64>,
    pub rpm_start: Option<f64>,
    pub rpm_end: Option<f64>,
    pub micro: Option<MicroGeometry>,
    pub housing: Option<EdriveHousingAcousticModel>,
}

/// Static transmission error, mesh stiffness ripple, GMF harmonics, and radiated whine summary
/// for one gear mesh stage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GearNvhPairSummary {
    pub comp: String,
    pub kind: String,
    pub z1: u32,
    pub z2: u32,
    pub module_n_m: f64,
    pub pressure_angle_deg: f64,
    pub helix_angle_deg: f64,
    pub face_width_m: f64,
    pub pinion_rpm: f64,
    pub torque_nm: f64,
    pub contact_ratio_alpha: f64,
    pub contact_ratio_beta: f64,
    pub contact_ratio_total: f64,
    pub mean_stiffness_n_per_m: f64,
    pub stiffness_ripple_pct: f64,
    pub c_gamma_n_per_m2: f64,
    pub mean_ste_m: f64,
    pub ppte_m: f64,
    pub k_h_beta: f64,
    pub gmf_1x_hz: f64,
    pub gmf_2x_hz: f64,
    pub gmf_3x_hz: f64,
    pub ste_harmonics_m: Vec<f64>,
    pub mesh_force_harmonics_n: Vec<f64>,
    pub whine_spl_dba_1x: f64,
    pub whine_spl_dba_2x: f64,
    pub whine_spl_dba_3x: f64,
    pub overall_whine_spl_dba: f64,
    pub campbell_peak_spl_dba: f64,
    pub campbell_peak_rpm: f64,
    pub rpm_axis: Vec<f64>,
    pub overall_spl_dba_curve: Vec<f64>,
    pub order_1x_spl_dba: Vec<f64>,
    pub order_2x_spl_dba: Vec<f64>,
    pub order_3x_spl_dba: Vec<f64>,
    #[serde(default)]
    pub sideband_spl_dba: Vec<f64>,
    #[serde(default)]
    pub order_1x_freq_hz: Vec<f64>,
    #[serde(default)]
    pub order_2x_freq_hz: Vec<f64>,
    #[serde(default)]
    pub order_3x_freq_hz: Vec<f64>,
    pub phase_frac: Vec<f64>,
    pub ste_m: Vec<f64>,
    pub stiffness_n_per_m: Vec<f64>,
}

/// Aggregated gear NVH evaluation across all detected gear stages of a simulation case.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GearNvhCaseReport {
    pub pairs: Vec<GearNvhPairSummary>,
    #[serde(default)]
    pub housing_source: String,
}

/// Evaluates loaded STE, mesh stiffness ripple, GMF 1x/2x/3x dynamic excitation forces, and
/// housing-radiated whine SPL + analytical Campbell speed sweep for a single [`InvoluteGearPair`].
pub fn evaluate_gear_nvh_pair(
    pair: &InvoluteGearPair,
    comp: &str,
    kind: &str,
    pinion_rpm: f64,
    torque_nm: f64,
    housing: &EdriveHousingAcousticModel,
    rpm_range: Option<(f64, f64)>,
) -> Result<GearNvhPairSummary, String> {
    let rpm = pinion_rpm.abs().max(1.0);
    let torque = torque_nm.abs().max(1e-3);
    let mesh = solve_mesh_cycle(pair, torque, 64, 21)?;

    let k_min = mesh.stiffness_n_per_m.iter().copied().fold(f64::INFINITY, f64::min);
    let k_max = mesh.stiffness_n_per_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let stiffness_ripple_pct =
        if mesh.mean_stiffness_n_per_m > 0.0 { 100.0 * (k_max - k_min).max(0.0) / mesh.mean_stiffness_n_per_m } else { 0.0 };

    let exc = gear_mesh_order_excitations(&mesh, pair.z1, 3);
    let gmf_1x_hz = pair.z1 as f64 * rpm / 60.0;
    let gmf_2x_hz = 2.0 * gmf_1x_hz;
    let gmf_3x_hz = 3.0 * gmf_1x_hz;

    let mut whine_h = [-120.0_f64; 3];
    let mut p_sq_a_sum = 0.0_f64;
    for (idx, e) in exc.iter().enumerate().take(3) {
        let f = e.order * rpm / 60.0;
        let (_, p_rms, spl_a) = housing.radiate_tone(f, e.force_amplitude_n);
        whine_h[idx] = spl_a;
        let p_a = p_rms * 10.0_f64.powf(weighting_db(f, Weighting::A) / 20.0);
        p_sq_a_sum += p_a * p_a;
    }
    let overall_whine_spl_dba = pa_to_db_spl(p_sq_a_sum.sqrt());

    let (r_lo, r_hi) = match rpm_range {
        Some((a, b)) if a >= 0.0 && b > a => (a, b),
        _ => ((0.25 * rpm).max(100.0), (2.0 * rpm).max(rpm + 500.0)),
    };
    // High-resolution Campbell sweep (201 base points) plus adaptive local refinement around
    // every housing-mode / GMF-order resonance crossing f_mode / order * 60.
    let n_rpm_base = 201usize;
    let mut rpm_axis: Vec<f64> = (0..n_rpm_base)
        .map(|i| r_lo + (r_hi - r_lo) * (i as f64) / ((n_rpm_base - 1) as f64))
        .collect();
    for m in &housing.modes {
        for e in exc.iter().take(3) {
            if e.order > 0.0 {
                let r_cross = 60.0 * m.freq_hz / e.order;
                if r_cross > r_lo && r_cross < r_hi {
                    let bw = (0.05 * r_cross).max(2.0 * m.damping_ratio.max(0.005) * r_cross);
                    for j in -5..=5 {
                        let rr = r_cross + bw * (j as f64) / 5.0;
                        if rr >= r_lo && rr <= r_hi {
                            rpm_axis.push(rr);
                        }
                    }
                }
            }
        }
    }
    rpm_axis.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    rpm_axis.dedup_by(|a, b| (*a - *b).abs() <= 1e-6 * (1.0 + b.abs()));
    let n_rpm = rpm_axis.len();
    let mut overall_spl_dba_curve = Vec::with_capacity(n_rpm);
    let mut order_1x_spl_dba = Vec::with_capacity(n_rpm);
    let mut order_2x_spl_dba = Vec::with_capacity(n_rpm);
    let mut order_3x_spl_dba = Vec::with_capacity(n_rpm);
    let mut sideband_spl_dba = Vec::with_capacity(n_rpm);
    let mut order_1x_freq_hz = Vec::with_capacity(n_rpm);
    let mut order_2x_freq_hz = Vec::with_capacity(n_rpm);
    let mut order_3x_freq_hz = Vec::with_capacity(n_rpm);
    let mut campbell_peak_spl_dba = -120.0_f64;
    let mut campbell_peak_rpm = r_lo;
    let sb_force = exc.first().map(|e| 0.15 * e.force_amplitude_n).unwrap_or(0.0);

    for &r in &rpm_axis {
        let mut p2 = 0.0;
        let mut spls = [-120.0_f64; 3];
        for (io, e) in exc.iter().enumerate().take(3) {
            let f = e.order * r / 60.0;
            let (_, p_rms, spl_a) = housing.radiate_tone(f, e.force_amplitude_n);
            spls[io] = spl_a;
            let p_a = p_rms * 10.0_f64.powf(weighting_db(f, Weighting::A) / 20.0);
            p2 += p_a * p_a;
        }
        // +/- 1x shaft-order modulation sidebands around 1x GMF
        let f_gmf1 = (pair.z1 as f64) * r / 60.0;
        let f_shaft = r / 60.0;
        let mut p2_sb = 0.0;
        for f_sb in [(f_gmf1 - f_shaft).max(1.0), f_gmf1 + f_shaft] {
            let (_, p_rms, _) = housing.radiate_tone(f_sb, sb_force);
            let p_a = p_rms * 10.0_f64.powf(weighting_db(f_sb, Weighting::A) / 20.0);
            p2_sb += p_a * p_a;
        }
        let tot = pa_to_db_spl(p2.sqrt());
        order_1x_spl_dba.push(spls[0]);
        order_2x_spl_dba.push(spls[1]);
        order_3x_spl_dba.push(spls[2]);
        sideband_spl_dba.push(pa_to_db_spl(p2_sb.sqrt()));
        order_1x_freq_hz.push(f_gmf1);
        order_2x_freq_hz.push(2.0 * f_gmf1);
        order_3x_freq_hz.push(3.0 * f_gmf1);
        overall_spl_dba_curve.push(tot);
        if tot > campbell_peak_spl_dba {
            campbell_peak_spl_dba = tot;
            campbell_peak_rpm = r;
        }
    }

    let mesh_force_harmonics_n: Vec<f64> = exc.iter().map(|e| e.force_amplitude_n).collect();

    Ok(GearNvhPairSummary {
        comp: comp.to_string(),
        kind: kind.to_string(),
        z1: pair.z1,
        z2: pair.z2,
        module_n_m: pair.module_n_m,
        pressure_angle_deg: pair.pressure_angle_n_rad.to_degrees(),
        helix_angle_deg: pair.helix_angle_rad.to_degrees(),
        face_width_m: pair.face_width_m,
        pinion_rpm: rpm,
        torque_nm: torque,
        contact_ratio_alpha: mesh.geom.eps_alpha,
        contact_ratio_beta: mesh.geom.eps_beta,
        contact_ratio_total: mesh.geom.eps_gamma,
        mean_stiffness_n_per_m: mesh.mean_stiffness_n_per_m,
        stiffness_ripple_pct,
        c_gamma_n_per_m2: mesh.c_gamma_n_per_m2,
        mean_ste_m: mesh.mean_ste_m,
        ppte_m: mesh.ppte_m,
        k_h_beta: mesh.k_h_beta,
        gmf_1x_hz,
        gmf_2x_hz,
        gmf_3x_hz,
        ste_harmonics_m: mesh.ste_harmonics_m.iter().take(3).copied().collect(),
        mesh_force_harmonics_n,
        whine_spl_dba_1x: whine_h[0],
        whine_spl_dba_2x: whine_h[1],
        whine_spl_dba_3x: whine_h[2],
        overall_whine_spl_dba,
        campbell_peak_spl_dba,
        campbell_peak_rpm,
        rpm_axis,
        overall_spl_dba_curve,
        order_1x_spl_dba,
        order_2x_spl_dba,
        order_3x_spl_dba,
        sideband_spl_dba,
        order_1x_freq_hz,
        order_2x_freq_hz,
        order_3x_freq_hz,
        phase_frac: mesh.phase_frac,
        ste_m: mesh.ste_m,
        stiffness_n_per_m: mesh.stiffness_n_per_m,
    })
}

fn is_gear_component_kind(kind: &str) -> bool {
    matches!(kind, "gear" | "gearbox" | "elastic_gear" | "gear_3d" | "planetary")
}

fn channel_steady_magnitude(res: &CaseResult, ch_idx: usize) -> Option<f64> {
    let vals = res.channel_cow(ch_idx);
    if vals.is_empty() {
        return None;
    }
    let start = vals.len() / 2;
    let slice = &vals[start..];
    let mut sum = 0.0;
    let mut cnt = 0usize;
    let mut peak = 0.0_f64;
    for &v in slice {
        if v.is_finite() {
            let a = v.abs();
            sum += a;
            peak = peak.max(a);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return None;
    }
    let mean = sum / cnt as f64;
    Some(if mean > 1e-9 { mean } else { peak })
}

fn extract_speed_and_torque(project: &Project, comp: &Component, res: &CaseResult) -> (f64, f64) {
    // Collect names of the gear component itself and any directly connected components (shafts/motors/loads).
    let mut neighbor_names: Vec<String> = vec![comp.name.to_ascii_lowercase()];
    for conn in &project.connections {
        let other_id = if conn.a.comp == comp.id {
            Some(conn.b.comp)
        } else if conn.b.comp == comp.id {
            Some(conn.a.comp)
        } else {
            None
        };
        if let Some(oid) = other_id
            && let Some(other) = project.components.iter().find(|c| c.id == oid)
        {
            neighbor_names.push(other.name.to_ascii_lowercase());
        }
    }

    let mut speed_rpm: Option<f64> = None;
    let mut torque_nm: Option<f64> = None;

    for pass in 0..2 {
        for (idx, ch) in res.channels.iter().enumerate() {
            let cl = ch.comp.to_ascii_lowercase();
            let nl = ch.name.to_ascii_lowercase();
            let related = pass == 1 || neighbor_names.iter().any(|n| cl == *n || cl.contains(n));
            if !related {
                continue;
            }
            if speed_rpm.is_none()
                && (ch.unit == "rad/s" || ch.unit.eq_ignore_ascii_case("rpm") || nl.contains("speed") || nl.contains("omega"))
                && let Some(val) = channel_steady_magnitude(res, idx)
                && val > 1e-6
            {
                let rpm = if ch.unit.eq_ignore_ascii_case("rpm") { val } else { val * 60.0 / TAU };
                if rpm.is_finite() && rpm > 1.0 {
                    speed_rpm = Some(rpm);
                }
            }
            if torque_nm.is_none()
                && (ch.unit.contains("N·m") || ch.unit.eq_ignore_ascii_case("nm") || nl.contains("torque"))
                && let Some(val) = channel_steady_magnitude(res, idx)
                && val > 1e-6
            {
                torque_nm = Some(val);
            }
        }
    }

    (speed_rpm.unwrap_or(1500.0), torque_nm.unwrap_or(100.0))
}

fn infer_gear_pair_for_component(
    project: &Project,
    comp: &Component,
    res: &CaseResult,
    overrides: &GearNvhOverrides,
) -> (InvoluteGearPair, f64, f64) {
    let p = P { comp, project, case: res.case };

    let (z1_def, z2_def, mod_def, alpha_def, beta_def, width_def) = match comp.kind.as_str() {
        "gear" | "gearbox" => {
            let zi = p.int("teeth_in").unwrap_or(0);
            let zo = p.int("teeth_out").unwrap_or(0);
            let ratio = p.num("ratio").unwrap_or(-0.5).abs().clamp(0.08, 12.0);
            let (z1, z2) = if zi >= 6 && zo >= 6 {
                (zi as u32, zo as u32)
            } else {
                let z1 = 20u32;
                let z2 = ((z1 as f64) / ratio).round().clamp(12.0, 200.0) as u32;
                (z1, z2)
            };
            (z1, z2, 0.003, 20.0, 0.0, 0.025)
        }
        "elastic_gear" | "gear_3d" => {
            let ra = p.num("ra").unwrap_or(0.05).abs().max(0.005);
            let rb = p.num("rb").unwrap_or(0.10).abs().max(0.005);
            let ta = p.int("teeth_a").unwrap_or(0);
            let tb = p.int("teeth_b").unwrap_or(0);
            let alpha = if comp.kind == "gear_3d" { p.num("alpha").unwrap_or(20.0) } else { 20.0 };
            let beta = if comp.kind == "gear_3d" { p.num("beta").unwrap_or(0.0) } else { 0.0 };
            let (z1, z2) = if ta >= 6 && tb >= 6 {
                (ta as u32, tb as u32)
            } else {
                let z1 = 20u32;
                let z2 = ((z1 as f64) * rb / ra).round().clamp(12.0, 200.0) as u32;
                (z1, z2)
            };
            let mn = (2.0 * ra * beta.to_radians().cos() / (z1 as f64)).clamp(0.0005, 0.05);
            let width = (10.0 * mn).clamp(0.010, 0.12);
            (z1, z2, mn, alpha, beta, width)
        }
        "planetary" => {
            let zs_in = p.int("teeth_sun").unwrap_or(0);
            let zr_in = p.int("teeth_ring").unwrap_or(0);
            let t0 = p.num("t0").unwrap_or(-2.5).abs().clamp(1.5, 8.0);
            let (z_sun, z_ring) = if zs_in >= 6 && zr_in >= 18 && zr_in > zs_in + 6 {
                (zs_in as u32, zr_in as u32)
            } else {
                let zs = 24u32;
                let zr = ((zs as f64) * t0).round().clamp(40.0, 180.0) as u32;
                (zs, zr)
            };
            let z_planet = ((z_ring.saturating_sub(z_sun)) / 2).max(12);
            (z_sun, z_planet, 0.0025, 20.0, 0.0, 0.022)
        }
        _ => (20, 40, 0.003, 20.0, 0.0, 0.025),
    };

    // Prefer explicit component geometry parameters (never guess helix angle from component names).
    let mod_param = p.num("module_mm").ok().filter(|&v| v > 0.0).map(|v| v * 1e-3);
    let alpha_param = p.num("pressure_angle_deg").ok().filter(|&v| v > 0.0);
    let helix_param = p.num("helix_angle_deg").ok();
    let width_param = p.num("face_width_mm").ok().filter(|&v| v > 0.0).map(|v| v * 1e-3);
    let tip_relief_param = p.num("tip_relief_um").ok().filter(|&v| v > 0.0).map(|v| v * 1e-6);

    let z1 = overrides.z1.unwrap_or(z1_def).max(6);
    let z2 = overrides.z2.unwrap_or(z2_def).max(6);
    let module_n_m = overrides.module_n_m.or(mod_param).unwrap_or(mod_def).clamp(0.0003, 0.1);
    let alpha_deg = overrides.pressure_angle_deg.or(alpha_param).unwrap_or(alpha_def).clamp(10.0, 35.0);
    let helix_deg = overrides.helix_angle_deg.or(helix_param).unwrap_or(beta_def).clamp(-45.0, 45.0);
    let face_width_m = overrides.face_width_m.or(width_param).unwrap_or(width_def).max(0.002);

    let mut pair = InvoluteGearPair::helical(z1, z2, module_n_m, helix_deg, face_width_m);
    pair.pressure_angle_n_rad = alpha_deg.to_radians();
    if let Some(micro) = overrides.micro {
        pair.micro = micro;
    } else if let Some(c_a) = tip_relief_param {
        pair.micro.tip_relief_pinion_m = c_a;
        pair.micro.tip_relief_wheel_m = c_a;
    }

    let (rpm_case, torque_case) = extract_speed_and_torque(project, comp, res);
    let rpm = overrides.pinion_rpm.unwrap_or(rpm_case);
    let torque = overrides.torque_nm.unwrap_or(torque_case);
    (pair, rpm, torque)
}

/// Extracts structural housing modes from `res.modes` (ignoring rigid-body modes below 10 Hz).
/// Returns `None` when no elastic FE/modal modes are available.
fn housing_model_from_case_modes(res: &CaseResult) -> Option<(EdriveHousingAcousticModel, String)> {
    let mut modes = Vec::new();
    for m in &res.modes {
        if !m.freq.is_finite() || m.freq <= 10.0 {
            continue;
        }
        let eff = (m.eff_mass[0] * m.eff_mass[0]
            + m.eff_mass[1] * m.eff_mass[1]
            + m.eff_mass[2] * m.eff_mass[2])
            .sqrt();
        let (modal_mass_kg, participation) = if eff.is_finite() && eff > 1e-4 {
            (eff.max(0.5), 0.70)
        } else {
            (10.0, 0.35)
        };
        let damping_ratio = if m.damping.is_finite() && m.damping > 0.0 {
            m.damping.clamp(0.005, 0.2)
        } else {
            0.025
        };
        modes.push(HousingMode { freq_hz: m.freq, damping_ratio, modal_mass_kg, participation });
    }
    if modes.is_empty() {
        return None;
    }
    let count = modes.len();
    let mut model = EdriveHousingAcousticModel::default();
    model.modes = modes;
    Some((model, format!("FE modal ({count} modes)")))
}

/// Extracts gear pair parameters, operating speed, and transmitted torque from `gear` / `gearbox` /
/// `elastic_gear` / `gear_3d` / `planetary` components in `project` + `res` and evaluates STE,
/// mesh stiffness ripple, GMF 1x/2x/3x harmonics, and housing-radiated whine order metrics.
pub fn evaluate_gear_nvh_from_case(
    project: &Project,
    res: &CaseResult,
    comp_filter: Option<&str>,
    overrides: &GearNvhOverrides,
) -> Result<GearNvhCaseReport, String> {
    let q = comp_filter.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let (housing, housing_source) = if let Some(ref h) = overrides.housing {
        (h.clone(), format!("override ({} modes)", h.modes.len()))
    } else if let Some((h, src)) = housing_model_from_case_modes(res) {
        (h, src)
    } else {
        (EdriveHousingAcousticModel::default(), "analytic 4-mode fallback".to_string())
    };
    let rpm_range = match (overrides.rpm_start, overrides.rpm_end) {
        (Some(a), Some(b)) if a >= 0.0 && b > a => Some((a, b)),
        _ => None,
    };

    let mut pairs = Vec::new();
    for comp in &project.components {
        if !is_gear_component_kind(&comp.kind) {
            continue;
        }
        if let Some(ref f) = q
            && !comp.name.to_ascii_lowercase().contains(f)
        {
            continue;
        }
        let (pair, rpm, torque) = infer_gear_pair_for_component(project, comp, res, overrides);
        let summary = evaluate_gear_nvh_pair(&pair, &comp.name, &comp.kind, rpm, torque, &housing, rpm_range)?;
        pairs.push(summary);
    }

    if pairs.is_empty() {
        return Err(match comp_filter {
            Some(name) => format!("no gear component matching '{name}' found in project"),
            None => "no gear, gearbox, elastic_gear, gear_3d, or planetary components found in project".into(),
        });
    }
    Ok(GearNvhCaseReport { pairs, housing_source })
}

fn push_gear_metric(res: &mut CaseResult, comp: &str, name: &str, value: f64, unit: &str) {
    if !value.is_finite() {
        return;
    }
    if let Some(existing) = res.metrics.iter_mut().find(|m| m.0 == comp && m.1 == name) {
        existing.2 = value;
        existing.3 = unit.to_string();
    } else {
        res.metrics.push((comp.to_string(), name.to_string(), value, unit.to_string()));
    }
}

/// Appends gear NVH metrics and STE / stiffness / Campbell whine curves into `res`.
pub fn append_gear_nvh_to_case(res: &mut CaseResult, report: &GearNvhCaseReport) {
    for p in &report.pairs {
        let comp = &p.comp;
        push_gear_metric(res, comp, "gear NVH PPTE", p.ppte_m, "m");
        push_gear_metric(res, comp, "gear NVH mean mesh stiffness", p.mean_stiffness_n_per_m, "N/m");
        push_gear_metric(res, comp, "gear NVH stiffness ripple", p.stiffness_ripple_pct, "%");
        push_gear_metric(res, comp, "gear NVH face load factor K_Hbeta", p.k_h_beta, "-");
        push_gear_metric(res, comp, "gear NVH GMF 1x", p.gmf_1x_hz, "Hz");
        push_gear_metric(res, comp, "gear NVH whine SPL 1x", p.whine_spl_dba_1x, "dB(A)");
        push_gear_metric(res, comp, "gear NVH whine SPL overall", p.overall_whine_spl_dba, "dB(A)");
        push_gear_metric(res, comp, "gear NVH Campbell peak SPL", p.campbell_peak_spl_dba, "dB(A)");
        push_gear_metric(res, comp, "gear NVH Campbell peak speed", p.campbell_peak_rpm, "rpm");

        let push_curve = |res: &mut CaseResult, name: &str, x_name: &str, x_unit: &str, unit: &str, x: Vec<f64>, y: Vec<f64>| {
            if x.is_empty() || x.len() != y.len() {
                return;
            }
            res.curves.retain(|c| !(c.comp == *comp && c.name == name));
            res.curves.push(Curve {
                comp: comp.clone(),
                name: name.to_string(),
                x_name: x_name.into(),
                x_unit: x_unit.into(),
                unit: unit.into(),
                x,
                y,
                log_x: false,
                log_y: false,
                domain: CurveDomain::Other,
            });
        };

        push_curve(res, "Gear NVH STE (1 mesh cycle)", "Mesh phase", "-", "m", p.phase_frac.clone(), p.ste_m.clone());
        push_curve(
            res,
            "Gear NVH mesh stiffness",
            "Mesh phase",
            "-",
            "N/m",
            p.phase_frac.clone(),
            p.stiffness_n_per_m.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell whine SPL",
            "Pinion speed",
            "rpm",
            "dB(A)",
            p.rpm_axis.clone(),
            p.overall_spl_dba_curve.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell 1x GMF",
            "Pinion speed",
            "rpm",
            "dB(A)",
            p.rpm_axis.clone(),
            p.order_1x_spl_dba.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell 2x GMF",
            "Pinion speed",
            "rpm",
            "dB(A)",
            p.rpm_axis.clone(),
            p.order_2x_spl_dba.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell 3x GMF",
            "Pinion speed",
            "rpm",
            "dB(A)",
            p.rpm_axis.clone(),
            p.order_3x_spl_dba.clone(),
        );
        push_curve(
            res,
            "Gear NVH sideband SPL",
            "Pinion speed",
            "rpm",
            "dB(A)",
            p.rpm_axis.clone(),
            p.sideband_spl_dba.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell order-RPM 1x GMF",
            "Pinion speed",
            "rpm",
            "Hz",
            p.rpm_axis.clone(),
            p.order_1x_freq_hz.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell order-RPM 2x GMF",
            "Pinion speed",
            "rpm",
            "Hz",
            p.rpm_axis.clone(),
            p.order_2x_freq_hz.clone(),
        );
        push_curve(
            res,
            "Gear NVH Campbell order-RPM 3x GMF",
            "Pinion speed",
            "rpm",
            "Hz",
            p.rpm_axis.clone(),
            p.order_3x_freq_hz.clone(),
        );
    }
}

/// Automatically evaluates gear NVH after a drivetrain/gearbox run whenever `project` contains
/// gear components (`gear`, `gearbox`, `elastic_gear`, `gear_3d`, `planetary`), appending STE,
/// mesh stiffness ripple, GMF harmonics, and Campbell whine curves to `res`.
pub fn run_gear_nvh_post_analysis(project: &Project, res: &mut CaseResult) -> Option<GearNvhCaseReport> {
    if res.error.is_some() || !project.components.iter().any(|c| is_gear_component_kind(&c.kind)) {
        return None;
    }
    let report = evaluate_gear_nvh_from_case(project, res, None, &GearNvhOverrides::default()).ok()?;
    res.log.push(format!("gear NVH housing model: {}", report.housing_source));
    append_gear_nvh_to_case(res, &report);
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Component, Project, Value};
    use crate::result::ChannelMeta;
    use crate::run::empty_result;
    use std::collections::BTreeMap;

    #[test]
    fn spur_vs_helical_nvh_mesh_ripple_and_gmf_harmonics() {
        let spur = InvoluteGearPair::spur(20, 60, 0.003, 0.028);
        let helical = InvoluteGearPair::helical(20, 60, 0.003, 20.0, 0.028);
        let housing = EdriveHousingAcousticModel::default();

        let s_res = evaluate_gear_nvh_pair(&spur, "SpurStage", "gear", 3000.0, 150.0, &housing, Some((1000.0, 6000.0)))
            .expect("spur NVH");
        let h_res =
            evaluate_gear_nvh_pair(&helical, "HelicalStage", "gear", 3000.0, 150.0, &housing, Some((1000.0, 6000.0)))
                .expect("helical NVH");

        // Exact gear-mesh frequency f_GMF = z1 * rpm / 60 = 20 * 3000 / 60 = 1000 Hz
        assert!((s_res.gmf_1x_hz - 1000.0).abs() < 1e-9);
        assert!((s_res.gmf_2x_hz - 2000.0).abs() < 1e-9);
        assert!((s_res.gmf_3x_hz - 3000.0).abs() < 1e-9);

        // Helical overlap reduces mesh stiffness ripple and peak-to-peak transmission error
        assert!(h_res.contact_ratio_beta > 0.5 && h_res.contact_ratio_total > s_res.contact_ratio_total);
        assert!(
            h_res.ppte_m < s_res.ppte_m && h_res.stiffness_ripple_pct < s_res.stiffness_ripple_pct,
            "expected helical PPTE ({:.3e}) and ripple ({:.1}%) < spur ({:.3e}, {:.1}%)",
            h_res.ppte_m,
            h_res.stiffness_ripple_pct,
            s_res.ppte_m,
            s_res.stiffness_ripple_pct
        );
        assert!(s_res.campbell_peak_spl_dba.is_finite() && s_res.campbell_peak_spl_dba > 20.0);
    }

    #[test]
    fn post_run_gear_nvh_extracts_gearbox_and_appends_metrics() {
        let mut proj = Project::default();
        let mut params = BTreeMap::new();
        params.insert("teeth_in".into(), Value::Int(24));
        params.insert("teeth_out".into(), Value::Int(72));
        params.insert("ratio".into(), Value::Num(-1.0 / 3.0));
        proj.components.push(Component {
            id: 1,
            kind: "gearbox".into(),
            name: "MainReducer".into(),
            pos: [0.0, 0.0],
            params,
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
            cad_link: None,
        });

        let mut res = empty_result(&proj, 0);
        res.time = vec![0.0, 0.5, 1.0];
        res.channels = vec![
            ChannelMeta { comp: "MainReducer".into(), name: "input speed".into(), unit: "rad/s".into() },
            ChannelMeta { comp: "MainReducer".into(), name: "input torque".into(), unit: "N·m".into() },
        ];
        // 2400 rpm = 80 * pi rad/s -> GMF 1x = 24 * 2400 / 60 = 960 Hz
        let omega = 2400.0 * TAU / 60.0;
        res.data = vec![vec![omega, omega, omega], vec![120.0, 120.0, 120.0]];

        let rep = run_gear_nvh_post_analysis(&proj, &mut res).expect("gear NVH post-run report");
        assert_eq!(rep.pairs.len(), 1);
        let p = &rep.pairs[0];
        assert_eq!((p.z1, p.z2), (24, 72));
        assert!((p.pinion_rpm - 2400.0).abs() < 1e-6);
        assert!((p.torque_nm - 120.0).abs() < 1e-6);
        assert!((p.gmf_1x_hz - 960.0).abs() < 1e-6);
        assert!(res.metrics.iter().any(|m| m.0 == "MainReducer" && m.1 == "gear NVH PPTE"));
        assert!(res.metrics.iter().any(|m| m.0 == "MainReducer" && m.1 == "gear NVH whine SPL overall"));
        assert!(res.curves.iter().any(|c| c.comp == "MainReducer" && c.name == "Gear NVH Campbell whine SPL"));
    }
}
