//! Nonlinear magnetostriction transformer-hum acoustics, Dowell Litz-wire proximity-effect AC
//! resistance, medium-frequency iGSE core-loss helper, and solid-state circuit breaker (SSCB)
//! fault-interruption transient model.
//!
//! # Governing equations (SI units)
//!
//! ## 1. Nonlinear magnetostriction & transformer hum (Bozorth *Ferromagnetism*; Sablik & Jiles)
//!
//! Magnetostriction strain $\lambda(B)$ is an even function of magnetic flux density $B$ [T]
//! ($\lambda(-B) = \lambda(B)$):
//!
//! ```text
//! lambda(B) = lambda_s * tanh^2(B / B_s) - lambda_dip * (B / B_s)^2 * exp(-(B / B_s)^2)
//! ```
//!
//! Under sinusoidal grid excitation $B(t) = B_{\text{pk}} \sin(2\pi f t)$, even symmetry generates
//! exclusively even harmonics $2f, 4f, 6f, \dots$ (100/200/300 Hz for 50 Hz; 120/240/360 Hz for
//! 60 Hz). Core limb elongation amplitude $u_n = \frac{1}{2} L_{\text{core}} \Lambda_n$ produces
//! tank surface velocity $v_n = 2\pi f_n u_n |H_{\text{tank}}(f_n)|$ and Rayleigh baffled-surface
//! radiated sound power via [`crate::acoustics1d::special::piston_impedance`]:
//!
//! ```text
//! W_n = 0.5 * rho_0 * c_0 * S_rad * R_1(2 * k_n * a_eq) * |v_n|^2    [W]
//! ```
//!
//! ## 2. Dowell (1966) proximity-effect AC resistance for solid & Litz windings
//!
//! For copper resistivity $\rho_{\text{cu}}$ [$\Omega\cdot\text{m}$] at frequency $f$ [Hz], skin
//! depth $\delta = \sqrt{\rho_{\text{cu}} / (\pi \mu_0 f)}$, strand diameter $d_s$ [m], effective
//! square thickness $h_{\text{eff}} = \frac{\sqrt{\pi}}{2} d_s$, porosity $\eta \in (0, 1]$, and
//! effective winding layer count $m_{\text{eff}} = m_{\text{layers}} \sqrt{N_{\text{strands}}}$:
//!
//! ```text
//! Delta = (h_eff / delta) * sqrt(eta)
//! M'(Delta) = (sinh(2*Delta) + sin(2*Delta)) / (cosh(2*Delta) - cos(2*Delta))
//! D'(Delta) = (sinh(Delta) - sin(Delta)) / (cosh(Delta) + cos(Delta))
//! F_R(Delta, m) = Delta * [ M'(Delta) + (2/3) * (m^2 - 1) * D'(Delta) ]
//! ```
//!
//! Low-frequency asymptotic limit: $F_R(\Delta, m) = 1 + \frac{5 m^2 - 1}{45} \Delta^4 + O(\Delta^8)$.
//!
//! ## 3. Medium-frequency iGSE core loss helper
//!
//! Evaluates Venkatachalam et al. (PESC 2002) iGSE via [`super::loss::igse_waveform_power_density`]
//! on piecewise-linear trapezoidal / DAB square-voltage flux waveforms $B(t)$.
//!
//! ## 4. Solid-State Circuit Breaker (SSCB) fault-interruption transient
//!
//! Solves the fault current rise $L \frac{di}{dt} + R i = V_{\text{src}}$ through detection and
//! turn-off delay $t_{\text{det}} + t_{\text{off}}$, followed by MOV/TVS clamping demagnetization
//! $L \frac{di}{dt} + R i = V_{\text{src}} - V_{\text{clamp}} < 0$, computing peak let-through
//! current $I_{\text{peak}}$, total clearing time $t_{\text{clear}}$, and MOV absorbed energy
//! $E_{\text{mov}} = \int V_{\text{clamp}} i(t)\,dt$.

use super::MU0;
use super::loss::{igse_waveform_power_density, steinmetz_power_density};
use crate::acoustics1d::special::piston_impedance;
use crate::psychoacoustics::{Weighting, pa_to_db_spl, weighting_db};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// =================================================================================================
// 1. Nonlinear Magnetostriction & Transformer Hum Acoustics
// =================================================================================================

/// Nonlinear magnetostriction strain curve $\lambda(B)$ (even in $B$, dimensionless strain [m/m]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MagnetostrictionCurve {
    /// Saturation magnetostriction $\lambda_s$ [m/m] (e.g. `8e-6` for non-oriented silicon steel, `1.8e-6` for GOES).
    pub lambda_sat: f64,
    /// Saturation flux density scale $B_s$ [T] (typically `1.2`–`1.6` T).
    pub b_sat_t: f64,
    /// Optional low-field negative magnetostriction dip amplitude $\lambda_{\text{dip}}$ [m/m]
    /// (zero for isotropic steel; positive for compressed grain-oriented electrical steel).
    pub lambda_dip: f64,
}

impl MagnetostrictionCurve {
    /// Typical non-oriented silicon electrical steel ($\lambda_s = 8\ \mu\varepsilon$, $B_s = 1.25\text{ T}$).
    pub fn non_oriented_silicon_steel() -> Self {
        Self { lambda_sat: 8.0e-6, b_sat_t: 1.25, lambda_dip: 0.0 }
    }

    /// Typical grain-oriented electrical steel (GOES M4/M5 class, low $\lambda_s = 2.0\ \mu\varepsilon$,
    /// slight negative dip at low flux density, sharp rise near saturation).
    pub fn grain_oriented_transformer_steel() -> Self {
        Self { lambda_sat: 2.2e-6, b_sat_t: 1.45, lambda_dip: 0.45e-6 }
    }

    /// Amorphous / nanocrystalline medium-frequency transformer ribbon (low magnetostriction).
    pub fn nanocrystalline_ribbon() -> Self {
        Self { lambda_sat: 0.5e-6, b_sat_t: 1.15, lambda_dip: 0.0 }
    }

    /// Evaluates instantaneous magnetostriction strain $\lambda(B)$ [m/m] (strictly even in $B$).
    #[inline]
    pub fn strain(&self, b_tesla: f64) -> f64 {
        let u = b_tesla / self.b_sat_t.max(1e-6);
        let th = u.tanh();
        self.lambda_sat * th * th - self.lambda_dip * (u * u) * (-u * u).exp()
    }
}

/// Acoustic radiation specification of a transformer core & tank assembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformerHumModel {
    pub curve: MagnetostrictionCurve,
    /// Effective magnetic limb length $L_{\text{core}}$ [m].
    pub core_limb_length_m: f64,
    /// Total radiating tank/core surface area $S_{\text{rad}}$ [m²].
    pub radiating_area_m2: f64,
    /// Structural core-to-tank vibration transmissibility factor (dimensionless, typically `0.25`–`1.0`).
    pub tank_transmissibility: f64,
    /// Optional dominant tank structural resonance `(f_res_hz, damping_ratio)` for dynamic amplification.
    pub tank_resonance: Option<(f64, f64)>,
    /// Measurement distance $r$ [m] (e.g. `1.0` m or `3.0` m).
    pub mic_distance_m: f64,
    /// Air density $\rho_0$ [kg/m³].
    pub rho_air: f64,
    /// Speed of sound $c_0$ [m/s].
    pub c_air: f64,
}

impl Default for TransformerHumModel {
    /// Representative 1 MVA distribution / medium-frequency solid-state transformer core & enclosure.
    fn default() -> Self {
        Self {
            curve: MagnetostrictionCurve::grain_oriented_transformer_steel(),
            core_limb_length_m: 1.1,
            radiating_area_m2: 4.5,
            tank_transmissibility: 0.55,
            tank_resonance: Some((240.0, 0.08)),
            mic_distance_m: 1.0,
            rho_air: 1.204,
            c_air: 343.0,
        }
    }
}

/// Harmonic contribution of transformer hum at harmonic order $h \cdot f$ ($h = 2, 4, 6, \dots$).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumHarmonic {
    /// Harmonic multiplier of electrical frequency $f$ (even: `2, 4, 6, ...`).
    pub harmonic_order: u32,
    /// Acoustic frequency $f_h = h \cdot f$ [Hz].
    pub freq_hz: f64,
    /// Magnetostriction strain peak amplitude $\Lambda_h$ [m/m].
    pub strain_peak: f64,
    /// Surface peak velocity amplitude $v_h$ [m/s].
    pub velocity_peak_mps: f64,
    /// Radiated acoustic sound power $W_h$ [W].
    pub sound_power_w: f64,
    /// Unweighted far-field SPL at distance $r$ [dB SPL].
    pub spl_db: f64,
    /// A-weighted far-field SPL at distance $r$ [dB(A)].
    pub spl_dba: f64,
}

/// Complete transformer magnetostriction hum analysis result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformerHumResult {
    pub electrical_freq_hz: f64,
    pub b_peak_t: f64,
    /// Even-harmonic breakdown ($2f, 4f, 6f, \dots$).
    pub harmonics: Vec<HumHarmonic>,
    /// Total radiated acoustic sound power $W_{\text{tot}}$ [W].
    pub total_sound_power_w: f64,
    /// Total sound power level $L_W = 10 \log_{10}(W_{\text{tot}} / 10^{-12})$ [dB re 1 pW].
    pub sound_power_level_db: f64,
    /// Total unweighted SPL at `mic_distance_m` [dB SPL].
    pub overall_spl_db: f64,
    /// Total A-weighted SPL at `mic_distance_m` [dB(A)].
    pub overall_spl_dba: f64,
}

/// Evaluates harmonic magnetostriction vibration and Rayleigh radiated acoustic hum for a
/// sinusoidal flux density $B(t) = B_{\text{pk}} \sin(2\pi f t)$ up to `max_even_order` (e.g. `8`).
pub fn compute_transformer_hum(
    model: &TransformerHumModel,
    electrical_freq_hz: f64,
    b_peak_t: f64,
    max_even_order: u32,
) -> Result<TransformerHumResult, String> {
    if !(electrical_freq_hz > 0.0 && b_peak_t >= 0.0) {
        return Err("electrical_freq_hz must be positive and b_peak_t non-negative".into());
    }
    let n_samp = 256usize;
    let strain_wave: Vec<f64> = (0..n_samp)
        .map(|i| {
            let th = 2.0 * PI * i as f64 / n_samp as f64;
            model.curve.strain(b_peak_t * th.sin())
        })
        .collect();

    let max_h = max_even_order.max(2);
    let a_eq = (model.radiating_area_m2 / PI).sqrt();
    let r_mic = model.mic_distance_m.max(0.05);

    let mut harmonics = Vec::new();
    let mut total_w = 0.0;
    let mut p_sq_z = 0.0;
    let mut p_sq_a = 0.0;

    let mut h = 2u32;
    while h <= max_h {
        let (mut c_sum, mut s_sum) = (0.0, 0.0);
        for (i, &lam) in strain_wave.iter().enumerate() {
            let ang = 2.0 * PI * (h as f64) * (i as f64) / n_samp as f64;
            c_sum += lam * ang.cos();
            s_sum += lam * ang.sin();
        }
        let strain_peak = (2.0 / n_samp as f64) * c_sum.hypot(s_sum);
        let freq_hz = (h as f64) * electrical_freq_hz;

        let dyn_amp = if let Some((f_res, zeta)) = model.tank_resonance {
            let r = freq_hz / f_res.max(1.0);
            1.0 / ((1.0 - r * r).powi(2) + (2.0 * zeta.max(1e-3) * r).powi(2)).sqrt()
        } else {
            1.0
        };

        let u_peak = 0.5 * model.core_limb_length_m * strain_peak;
        let v_peak = 2.0 * PI * freq_hz * u_peak * model.tank_transmissibility * dyn_amp;

        let k = 2.0 * PI * freq_hz / model.c_air;
        let (r1, _) = piston_impedance(2.0 * k * a_eq);
        let w_rad = 0.5 * model.rho_air * model.c_air * model.radiating_area_m2 * r1.max(0.0) * v_peak * v_peak;
        let p_rms = (model.rho_air * model.c_air * w_rad / (2.0 * PI * r_mic * r_mic)).max(0.0).sqrt();
        let spl_db = pa_to_db_spl(p_rms);
        let wa_db = weighting_db(freq_hz, Weighting::A);
        let spl_dba = spl_db + wa_db;

        total_w += w_rad;
        p_sq_z += p_rms * p_rms;
        let p_a = p_rms * 10.0_f64.powf(wa_db / 20.0);
        p_sq_a += p_a * p_a;

        harmonics.push(HumHarmonic {
            harmonic_order: h,
            freq_hz,
            strain_peak,
            velocity_peak_mps: v_peak,
            sound_power_w: w_rad,
            spl_db,
            spl_dba,
        });
        h += 2;
    }

    let sound_power_level_db = 10.0 * (total_w.max(1e-24) / 1e-12).log10();
    Ok(TransformerHumResult {
        electrical_freq_hz,
        b_peak_t,
        harmonics,
        total_sound_power_w: total_w,
        sound_power_level_db,
        overall_spl_db: pa_to_db_spl(p_sq_z.sqrt()),
        overall_spl_dba: pa_to_db_spl(p_sq_a.sqrt()),
    })
}

// =================================================================================================
// 2. Dowell (1966) Proximity-Effect AC Resistance Factor (Solid & Litz Wire)
// =================================================================================================

/// Exact Dowell (1966) AC-to-DC resistance ratio $F_R(\Delta, m) = R_{\text{ac}} / R_{\text{dc}}$
/// for dimensionless layer thickness $\Delta = (h_{\text{eff}} / \delta) \sqrt{\eta}$ and effective
/// number of layers $m \ge 1$.
///
/// Asymptotic behavior:
/// * Small $\Delta \ll 1$: $F_R \approx 1 + \frac{5 m^2 - 1}{45} \Delta^4$ (exact Taylor series, no cancellation).
/// * Large $\Delta \gg 1$: $F_R \approx \Delta \frac{2 m^2 + 1}{3}$.
pub fn dowell_ac_resistance_factor(delta: f64, m_layers: f64) -> f64 {
    let d = delta.abs();
    let m = m_layers.max(1.0);
    if d < 1e-3 {
        let d4 = d * d * d * d;
        return 1.0 + ((5.0 * m * m - 1.0) / 45.0) * d4;
    }
    if d > 25.0 {
        return d * (1.0 + (2.0 / 3.0) * (m * m - 1.0));
    }
    let d2 = 2.0 * d;
    let m_prime = (d2.sinh() + d2.sin()) / (d2.cosh() - d2.cos()).max(1e-30);
    let d_prime = (d.sinh() - d.sin()) / (d.cosh() + d.cos()).max(1e-30);
    (d * (m_prime + (2.0 / 3.0) * (m * m - 1.0) * d_prime)).max(1.0)
}

/// Litz-wire or solid-round-wire winding AC resistance analysis via Dowell (1966) / Sullivan (1999).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LitzWindingSpec {
    /// Individual insulated strand copper diameter $d_s$ [m].
    pub strand_diameter_m: f64,
    /// Number of parallel strands per turn $N_s$ (`1` for solid round wire).
    pub strands_per_turn: u32,
    /// Number of physical winding layers $m$ (e.g. `1`–`6`).
    pub winding_layers: u32,
    /// Layer breadth porosity factor $\eta \in (0.1, 1.0]$ (copper width / window breadth).
    pub porosity: f64,
    /// Conductor resistivity $\rho$ [$\Omega\cdot\text{m}$] (`1.724e-8` for copper at 20 °C; `2.28e-8` at 100 °C).
    pub resistivity_ohm_m: f64,
    /// Total winding DC resistance $R_{\text{dc}}$ [$\Omega$].
    pub r_dc_ohm: f64,
}

/// Output of Litz-wire AC resistance calculation at a given frequency.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LitzAcResistanceResult {
    /// Electromagnetic skin depth $\delta$ [m].
    pub skin_depth_m: f64,
    /// Dimensionless Dowell parameter $\Delta$ [-].
    pub delta: f64,
    /// Effective layer count $m_{\text{eff}} = m \sqrt{N_s}$ [-].
    pub m_eff: f64,
    /// AC-to-DC resistance multiplier $F_R = R_{\text{ac}} / R_{\text{dc}}$ [-].
    pub f_r: f64,
    /// Resulting AC resistance $R_{\text{ac}} = F_R R_{\text{dc}}$ [$\Omega$].
    pub r_ac_ohm: f64,
}

/// Evaluates Dowell Litz-wire AC resistance factor at frequency `freq_hz` [Hz].
pub fn litz_wire_ac_resistance(spec: &LitzWindingSpec, freq_hz: f64) -> LitzAcResistanceResult {
    let f = freq_hz.max(0.0);
    let rho = spec.resistivity_ohm_m.max(1e-12);
    let m_eff = (spec.winding_layers.max(1) as f64) * (spec.strands_per_turn.max(1) as f64).sqrt();
    if f <= 0.0 {
        return LitzAcResistanceResult {
            skin_depth_m: f64::INFINITY,
            delta: 0.0,
            m_eff,
            f_r: 1.0,
            r_ac_ohm: spec.r_dc_ohm,
        };
    }
    let skin_depth_m = (rho / (PI * MU0 * f)).sqrt();
    let h_eff = 0.5 * PI.sqrt() * spec.strand_diameter_m.max(1e-9);
    let delta = (h_eff / skin_depth_m) * spec.porosity.clamp(0.05, 1.0).sqrt();
    let f_r = dowell_ac_resistance_factor(delta, m_eff);
    LitzAcResistanceResult {
        skin_depth_m,
        delta,
        m_eff,
        f_r,
        r_ac_ohm: f_r * spec.r_dc_ohm,
    }
}

// =================================================================================================
// 3. Medium-Frequency Transformer iGSE Core Loss Helper
// =================================================================================================

/// Medium-frequency (e.g. 10–50 kHz DAB / SST) transformer core loss result comparing non-sinusoidal
/// iGSE against sinusoidal Steinmetz at identical peak flux density $B_{\text{pk}}$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MfCoreLossResult {
    /// Switching frequency $f_{\text{sw}}$ [Hz].
    pub freq_hz: f64,
    /// Peak magnetic flux density $B_{\text{pk}}$ [T].
    pub b_peak_t: f64,
    /// iGSE volumetric core loss density for the actual trapezoidal/DAB waveform [W/m³].
    pub igse_loss_density_w_m3: f64,
    /// Equivalent sinusoidal Steinmetz volumetric loss density at `(freq_hz, b_peak_t)` [W/m³].
    pub steinmetz_sine_density_w_m3: f64,
    /// Total core loss $P_{\text{core}} = p_{\text{iGSE}} V_{\text{core}}$ [W].
    pub total_core_loss_w: f64,
}

/// Evaluates medium-frequency SST / DAB transformer core loss via Venkatachalam iGSE
/// ([`super::loss::igse_waveform_power_density`]) for a symmetric square-voltage (triangular flux)
/// or phase-shifted quasi-square-wave (trapezoidal flux) excitation with duty ratio `duty_eff` in `(0, 0.5]`.
///
/// For primary square-wave voltage amplitude $V_1$ [V], turns $N_1$, core cross-section $A_e$ [m²],
/// and effective pulse width $D_{\text{eff}} T$ ($D_{\text{eff}} = 0.5$ for full 50% square wave):
/// $B_{\text{pk}} = \frac{V_1 D_{\text{eff}}}{2 N_1 A_e f_{\text{sw}}}$.
pub fn mf_transformer_core_loss(
    v_primary_v: f64,
    n_turns_primary: u32,
    core_area_m2: f64,
    core_volume_m3: f64,
    freq_hz: f64,
    duty_eff: f64,
    ks: f64,
    alpha: f64,
    beta: f64,
) -> Result<MfCoreLossResult, String> {
    if !(v_primary_v > 0.0
        && n_turns_primary > 0
        && core_area_m2 > 0.0
        && core_volume_m3 > 0.0
        && freq_hz > 0.0)
    {
        return Err("transformer core geometry, voltage, turns, and frequency must be positive".into());
    }
    let d = duty_eff.clamp(0.05, 0.5);
    let t_per = 1.0 / freq_hz;
    let b_pk = (v_primary_v * d) / (2.0 * (n_turns_primary as f64) * core_area_m2 * freq_hz);

    // Construct one period of the piecewise-linear flux waveform B(t)
    let n_pts = 200usize;
    let t_rise = d * t_per;
    let t_flat = (0.5 - d) * t_per;
    let mut t = Vec::with_capacity(n_pts + 1);
    let mut b = Vec::with_capacity(n_pts + 1);
    for i in 0..=n_pts {
        let ti = t_per * i as f64 / n_pts as f64;
        let bi = if ti <= t_rise {
            -b_pk + 2.0 * b_pk * (ti / t_rise)
        } else if ti <= t_rise + t_flat {
            b_pk
        } else if ti <= 2.0 * t_rise + t_flat {
            b_pk - 2.0 * b_pk * ((ti - t_rise - t_flat) / t_rise)
        } else {
            -b_pk
        };
        t.push(ti);
        b.push(bi);
    }

    let igse_loss_density_w_m3 = igse_waveform_power_density(ks, alpha, beta, &t, &b);
    let steinmetz_sine_density_w_m3 = steinmetz_power_density(ks, alpha, beta, freq_hz, b_pk);
    Ok(MfCoreLossResult {
        freq_hz,
        b_peak_t: b_pk,
        igse_loss_density_w_m3,
        steinmetz_sine_density_w_m3,
        total_core_loss_w: igse_loss_density_w_m3 * core_volume_m3,
    })
}

// =================================================================================================
// 4. Solid-State Circuit Breaker (SSCB) Fault-Interruption Transient Helper
// =================================================================================================

/// Specification of a DC/MVDC SiC Solid-State Circuit Breaker (SSCB) with MOV/TVS clamping branch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SscbSpec {
    /// DC bus source voltage $V_{\text{src}}$ [V] (e.g. `800.0` V or `1500.0` V).
    pub v_source_v: f64,
    /// Fault loop inductance $L_{\text{line}}$ [H] (e.g. `25e-6` H).
    pub l_line_h: f64,
    /// Fault loop resistance $R_{\text{line}} + R_{\text{ds,on}}$ [$\Omega$].
    pub r_line_ohm: f64,
    /// Pre-fault load current $I_0$ [A].
    pub i_initial_a: f64,
    /// Overcurrent trip threshold $I_{\text{trip}}$ [A].
    pub i_trip_a: f64,
    /// Fault detection + gate-driver blanking + turn-off delay $t_{\text{det}}$ [s] (typically `1`–`5` µs for SiC).
    pub t_detect_s: f64,
    /// MOV / TVS clamping voltage $V_{\text{clamp}} > V_{\text{src}}$ [V] (typically `1.4`–`1.8 × V_src`).
    pub v_clamp_v: f64,
}

/// Output of an SSCB fault-interruption transient simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SscbFaultResult {
    /// Time vector [s].
    pub time_s: Vec<f64>,
    /// Breaker current $i(t)$ [A].
    pub current_a: Vec<f64>,
    /// Breaker voltage across switch/MOV $v_{\text{cb}}(t)$ [V].
    pub voltage_cb_v: Vec<f64>,
    /// Time when overcurrent threshold $I_{\text{trip}}$ is crossed [s].
    pub t_trip_s: f64,
    /// Time when gate turn-off initiates clamping [s].
    pub t_clamp_start_s: f64,
    /// Total fault clearing time when $i(t)$ returns to 0 [s].
    pub t_clear_s: f64,
    /// Peak let-through fault current $I_{\text{peak}}$ [A].
    pub i_peak_a: f64,
    /// Total energy absorbed by the MOV clamping network $E_{\text{mov}}$ [J].
    pub mov_energy_j: f64,
    /// Inductive energy stored at peak current $\frac{1}{2} L I_{\text{peak}}^2$ [J].
    pub inductive_energy_j: f64,
}

/// Advances $L\,di/dt + R\,i = v_{\text{net}}$ exactly over step `h` [s], returning `(i_next, integral_i_dt)`.
#[inline]
fn exact_rl_step(i0: f64, v_net: f64, r: f64, l: f64, h: f64) -> (f64, f64) {
    if h <= 0.0 {
        return (i0, 0.0);
    }
    if r <= 1e-15 {
        let i1 = i0 + (v_net / l) * h;
        return (i1, 0.5 * (i0 + i1) * h);
    }
    let i_inf = v_net / r;
    let alpha = (r / l) * h;
    let e = (-alpha).exp();
    let i1 = i_inf + (i0 - i_inf) * e;
    let int_i = i_inf * h + (l / r) * (i0 - i1);
    (i1, int_i)
}

/// Exact elapsed time within `(0, h]` for $L\,di/dt + R\,i = v_{\text{net}}$ starting at `i0` to hit `i_target`.
#[inline]
fn exact_rl_crossing_dt(i0: f64, i_target: f64, v_net: f64, r: f64, l: f64, h: f64) -> f64 {
    if r <= 1e-15 {
        let slope = v_net / l;
        if slope.abs() < 1e-18 {
            return 0.0;
        }
        return ((i_target - i0) / slope).clamp(0.0, h);
    }
    let i_inf = v_net / r;
    let num = i_inf - i_target;
    let den = i_inf - i0;
    if num * den <= 0.0 || den.abs() < 1e-18 {
        return h;
    }
    (-(l / r) * (num / den).ln()).clamp(0.0, h)
}

/// Simulates a bolted short-circuit fault interrupted by a SiC Solid-State Circuit Breaker (SSCB)
/// with MOV voltage clamping, splitting steps exactly at the trip crossing, clamp-initiation time
/// `t_clamp_start_s`, and current zero-crossing `t_clear_s`.
pub fn simulate_sscb_fault_interruption(spec: &SscbSpec) -> Result<SscbFaultResult, String> {
    if !(spec.v_source_v > 0.0 && spec.l_line_h > 0.0 && spec.r_line_ohm >= 0.0) {
        return Err("v_source_v and l_line_h must be positive, r_line_ohm >= 0".into());
    }
    if !(spec.v_clamp_v > spec.v_source_v) {
        return Err("MOV clamping voltage v_clamp_v must exceed v_source_v to force current to zero".into());
    }
    if !(spec.i_trip_a > spec.i_initial_a) {
        return Err("i_trip_a must exceed initial load current i_initial_a".into());
    }

    let l = spec.l_line_h;
    let r = spec.r_line_ohm;
    let v_src = spec.v_source_v;
    let v_cl = spec.v_clamp_v;
    let t_det = spec.t_detect_s.max(0.0);

    // Estimate timescale for clean sub-microsecond output sampling
    let t_rise_est = l * (spec.i_trip_a - spec.i_initial_a) / v_src;
    let t_demag_est = l * (spec.i_trip_a + v_src * t_det / l) / (v_cl - v_src);
    let t_est = (t_rise_est + t_det + t_demag_est).max(1e-6);
    let dt = (t_est / 400.0).min(t_det.max(1e-7) / 10.0).max(1e-9);

    let mut time_s = vec![0.0];
    let mut current_a = vec![spec.i_initial_a];
    let mut voltage_cb_v = vec![0.0];

    let mut t = 0.0;
    let mut i_curr = spec.i_initial_a;
    let mut t_trip_s: Option<f64> = None;
    let mut t_clamp_start_s: Option<f64> = None;
    let mut clamping = false;
    let mut i_peak_a = i_curr;
    let mut mov_energy_j = 0.0;

    let max_steps = 200_000usize;
    for _ in 0..max_steps {
        if !clamping {
            // Check whether this step reaches the exact clamp-initiation instant t_clamp_start_s
            if let Some(tc) = t_clamp_start_s
                && t + dt >= tc - 1e-15
            {
                let h_pre = (tc - t).max(0.0);
                if h_pre > 0.0 {
                    let (i_tc, _) = exact_rl_step(i_curr, v_src, r, l, h_pre);
                    t = tc;
                    i_curr = i_tc;
                    if i_curr > i_peak_a {
                        i_peak_a = i_curr;
                    }
                }
                clamping = true;
                time_s.push(t);
                current_a.push(i_curr);
                voltage_cb_v.push(v_cl);
                continue;
            }

            let (i_next, _) = exact_rl_step(i_curr, v_src, r, l, dt);
            if t_trip_s.is_none() && i_next >= spec.i_trip_a {
                let dt_trip = exact_rl_crossing_dt(i_curr, spec.i_trip_a, v_src, r, l, dt);
                let tt = t + dt_trip;
                let tc = tt + t_det;
                t_trip_s = Some(tt);
                t_clamp_start_s = Some(tc);
                // If clamp starts within this same step (e.g. tiny or zero t_detect_s), split immediately
                if tc <= t + dt + 1e-15 {
                    let h_pre = (tc - t).max(0.0);
                    let (i_tc, _) = exact_rl_step(i_curr, v_src, r, l, h_pre);
                    t = tc;
                    i_curr = i_tc;
                    if i_curr > i_peak_a {
                        i_peak_a = i_curr;
                    }
                    clamping = true;
                    time_s.push(t);
                    current_a.push(i_curr);
                    voltage_cb_v.push(v_cl);
                    continue;
                }
            }

            t += dt;
            i_curr = i_next;
            if i_curr > i_peak_a {
                i_peak_a = i_curr;
            }
            time_s.push(t);
            current_a.push(i_curr);
            voltage_cb_v.push(0.0);
        } else {
            let v_net = v_src - v_cl;
            let (i_next, int_i) = exact_rl_step(i_curr, v_net, r, l, dt);
            if i_next <= 0.0 {
                let dt_last = exact_rl_crossing_dt(i_curr, 0.0, v_net, r, l, dt);
                let (_, int_last) = exact_rl_step(i_curr, v_net, r, l, dt_last);
                mov_energy_j += v_cl * int_last;
                t += dt_last;
                time_s.push(t);
                current_a.push(0.0);
                voltage_cb_v.push(v_src);
                break;
            }
            mov_energy_j += v_cl * int_i;
            t += dt;
            i_curr = i_next;
            time_s.push(t);
            current_a.push(i_curr);
            voltage_cb_v.push(v_cl);
        }
    }

    let t_trip = t_trip_s.ok_or_else(|| "fault current never reached i_trip_a (check r_line_ohm)".to_string())?;
    let t_clamp = t_clamp_start_s.unwrap_or(t_trip);
    let inductive_energy_j = 0.5 * l * i_peak_a * i_peak_a;

    Ok(SscbFaultResult {
        time_s,
        current_a,
        voltage_cb_v,
        t_trip_s: t_trip,
        t_clamp_start_s: t_clamp,
        t_clear_s: t,
        i_peak_a,
        mov_energy_j,
        inductive_energy_j,
    })
}
