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

use super::involute::MeshCycleResult;
use crate::acoustics1d::special::piston_impedance;
use crate::psychoacoustics::{
    FieldType, LoudnessResult, OrderTrackingResult, TonalityResult, Weighting, analyze_tonality,
    order_tracking, pa_to_db_spl, roughness, sharpness, weighting_db, zwicker_loudness,
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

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
pub fn gear_mesh_order_excitations(
    mesh: &MeshCycleResult,
    z1: u32,
    n_harmonics: usize,
) -> Vec<OrderExcitation> {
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
    let rpm_axis: Vec<f64> = (0..nr)
        .map(|i| rpm_start + (rpm_end - rpm_start) * i as f64 / (nr - 1) as f64)
        .collect();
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
