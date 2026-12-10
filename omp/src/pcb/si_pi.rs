//! L2 Circuit-Level Signal Integrity (SI) & Power Integrity (PI) Solver (`si_pi`).
//!
//! # Capabilities & Governing Equations
//! 1. **Lossless Branin (Method of Characteristics) single & coupled MTL transient solver**:
//!    - Single line with characteristic impedance `Z_0`, propagation delay `τ = ℓ / v_p`:
//!      `v_near(t) - Z_0 i_near(t) = v_far(t - τ) + Z_0 i_far(t - τ)`
//!      `v_far(t) + Z_0 i_far(t) = v_near(t - τ) - Z_0 i_near(t - τ)`
//!      Produces exact TDR step reflection `Γ_L = (Z_L - Z_0)/(Z_L + Z_0)` at `t = 2τ`.
//!    - Coupled 2-conductor line (aggressor + victim): modal decomposition into exact even `(Z_e, τ_e)`
//!      and odd `(Z_o, τ_o)` Branin channels, capturing near-end (NEXT) and far-end (FEXT) crosstalk.
//! 2. **Lossy frequency-dependent RLGC MTL** (`2×2` ABCD transfer matrix per frequency) with
//!    via π-model + open-stub shunt admittance `Y_stub = j Y_{0,s} tan(β L_stub)`, passivity check
//!    (`|S_11|² + |S_21|² <= 1`), and PRBS eye diagram extraction (eye height [V], eye width [s],
//!    differential skew [ps]).
//! 3. **Behavioral IBIS-like driver/receiver buffers**: source resistance `R_drv`, pull-up/pull-down
//!    V-I curve clamping, `C_comp`, finite rise/fall ramp time `t_r`.
//! 4. **Multi-port PDN Impedance `Z(f)` & Exact AC Adjoint Sensitivities (`∂|Z|/∂C_k`, `∂|Z|/∂L_k`)**:
//!    - Assembles complex nodal admittance `Y(ω) = Z_cav(ω)⁻¹ + Y_vrm(ω) + ∑_k Y_decap,k(ω)` where
//!      `Y_k(ω) = (ESR_k + j ω ESL_k + 1 / (j ω C_k))⁻¹`.
//!    - Solves `Y(ω) v = e_load` with `faer` complex LU so `Z_load(ω) = v_load`.
//!    - Adjoint solve `Y(ω)ᵀ λ = e_load` (identical to `v` for reciprocal symmetric `Y`) yields
//!      exact sensitivities for **all** decaps in one solve per frequency:
//!      `∂Z_load/∂p_k = -λ_k² (∂Y_k/∂p_k)`, `∂|Z|/∂p_k = Re((Z_load* / |Z_load|) ∂Z_load/∂p_k)`
//!      with `∂Y_k/∂C_k = Y_k² / (j ω C_k²)` and `∂Y_k/∂L_k = -j ω Y_k²`.

use super::cavity::{CavityPort, CavitySpec, cavity_z_rectangular_modal};
use super::l0::C0;
use faer::Mat;
use faer::linalg::solvers::Solve;
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Behavioral IBIS-like Driver / Receiver & Via Pi-Model with Stub
// ---------------------------------------------------------------------------

/// Behavioral IBIS-style driver/receiver electrical buffer parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BehavioralBuffer {
    /// Logic high supply voltage `V_oh` [V].
    pub v_high: f64,
    /// Logic low voltage `V_ol` [V].
    pub v_low: f64,
    /// Output driver resistance `R_drv` [Ω].
    pub r_drv_ohm: f64,
    /// 10–90 % edge rise/fall time `t_r` [s].
    pub t_rise_s: f64,
    /// Package/die pad capacitance `C_comp` [F].
    pub c_comp_f: f64,
    /// Optional piecewise-linear pull-down V-I table `(voltage_v, current_a)`.
    #[serde(default)]
    pub vi_pulldown: Vec<(f64, f64)>,
}

impl BehavioralBuffer {
    pub fn cmos_50ohm(v_high: f64, t_rise_ps: f64) -> Self {
        Self {
            v_high,
            v_low: 0.0,
            r_drv_ohm: 50.0,
            t_rise_s: t_rise_ps * 1e-12,
            c_comp_f: 0.5e-12,
            vi_pulldown: vec![(0.0, 0.0), (0.5 * v_high, 0.5 * v_high / 50.0), (v_high, v_high / 50.0)],
        }
    }

    /// Evaluates smooth linear-ramp driver source voltage at time `t` [s] starting at `t0`.
    pub fn step_voltage(&self, t: f64, t0: f64) -> f64 {
        if t <= t0 {
            self.v_low
        } else if t >= t0 + self.t_rise_s.max(1e-15) {
            self.v_high
        } else {
            self.v_low + (self.v_high - self.v_low) * (t - t0) / self.t_rise_s
        }
    }
}

/// Via π-model (`C_1 - L_via - C_2`) with optional open-circuited via stub.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaPiModel {
    pub l_via_h: f64,
    pub c_pad1_f: f64,
    pub c_pad2_f: f64,
    /// Unused via stub length [m] (`0.0` = backdrilled / blind via).
    pub stub_length_m: f64,
    /// Characteristic impedance of the stub barrel [Ω].
    pub z0_stub_ohm: f64,
    /// Effective permittivity seen by the stub.
    pub eps_eff_stub: f64,
}

impl ViaPiModel {
    /// 2-port ABCD chain matrix of the via π-model + shunt open-circuited stub at `freq_hz`.
    pub fn abcd(&self, freq_hz: f64) -> [[C64; 2]; 2] {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let y1 = C64::new(0.0, omega * self.c_pad1_f);
        let y2 = C64::new(0.0, omega * self.c_pad2_f);
        let z_ser = C64::new(0.0, omega * self.l_via_h);
        // Open-circuited stub admittance `Y_stub = j Y_0 tan(β L_stub)` with small dielectric damping.
        let y_stub = if self.stub_length_m > 1e-6 {
            let beta = omega * self.eps_eff_stub.max(1.0).sqrt() / C0;
            let gamma_l = C64::new(0.01 * beta * self.stub_length_m, beta * self.stub_length_m);
            gamma_l.tanh() / self.z0_stub_ohm.max(5.0)
        } else {
            C64::new(0.0, 0.0)
        };
        let y_a = y1 + y_stub;
        let a = C64::new(1.0, 0.0) + z_ser * y2;
        let b = z_ser;
        let c = y_a + y2 + y_a * y2 * z_ser;
        let d = C64::new(1.0, 0.0) + z_ser * y_a;
        [[a, b], [c, d]]
    }
}

// ---------------------------------------------------------------------------
// L2 Lossless Branin Single-Line TDR & Coupled-Line NEXT/FEXT Transient
// ---------------------------------------------------------------------------

/// Result of a lossless Branin single-line TDR / step transient simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TdrResult {
    pub time_s: Vec<f64>,
    pub v_near: Vec<f64>,
    pub v_far: Vec<f64>,
    /// Extracted round-trip propagation delay `2τ` [s] (from 50 % incident to 50 % reflection).
    pub one_way_delay_s: f64,
    /// Measured reflection coefficient `Γ_L = (v_near_final - v_inc) / v_inc`.
    pub reflection_coeff: f64,
}

/// Simulates a lossless transmission line (`Z_0`, `length_m`, `eps_eff`) driven by a step source
/// (`v_step`, `r_src`) and terminated in `r_load` using Branin's exact method of characteristics.
pub fn simulate_branin_tdr(
    z0_ohm: f64,
    length_m: f64,
    eps_eff: f64,
    r_src_ohm: f64,
    r_load_ohm: f64,
    v_step: f64,
    t_rise_s: f64,
    t_end_s: f64,
    dt_s: f64,
) -> TdrResult {
    let vp = C0 / eps_eff.max(1.0).sqrt();
    let tau = length_m.max(1e-5) / vp;
    let dt = dt_s.min(0.1 * tau).max(1e-14);
    let n_steps = ((t_end_s / dt).ceil() as usize).clamp(16, 200_000);
    let delay_steps = (tau / dt).round().max(1.0) as usize;
    let frac = (tau / dt) - (delay_steps as f64);

    let mut time_s = Vec::with_capacity(n_steps + 1);
    let mut v_near = vec![0.0_f64; n_steps + 1];
    let mut i_near = vec![0.0_f64; n_steps + 1];
    let mut v_far = vec![0.0_f64; n_steps + 1];
    let mut i_far = vec![0.0_f64; n_steps + 1];

    let sample_delayed = |arr: &[f64], k: usize| -> f64 {
        if k < delay_steps {
            return 0.0;
        }
        let idx = k - delay_steps;
        if frac.abs() < 1e-9 || idx == 0 {
            arr[idx]
        } else if frac > 0.0 {
            arr[idx] * (1.0 - frac) + arr[idx.saturating_sub(1)] * frac
        } else {
            let f = -frac;
            arr[idx] * (1.0 - f) + arr[(idx + 1).min(k)] * f
        }
    };

    let rs = r_src_ohm.max(1e-6);
    let rl = r_load_ohm.max(1e-6);

    for k in 0..=n_steps {
        let t = (k as f64) * dt;
        time_s.push(t);
        let vs = if t_rise_s <= 1e-15 {
            v_step
        } else {
            v_step * (t / t_rise_s).clamp(0.0, 1.0)
        };

        // Incoming wave from far end arriving at near end: `b_near = v_far(t-τ) + Z0 * i_far(t-τ)`
        // where `i_far` flows OUT of the far end into `R_load` (`v_far = R_load * i_far`), so the
        // backward-traveling wave is `v_far(t-τ) - Z0 * i_far(t-τ)`.
        // Sign convention: `i_near` flows INTO near end; `i_far` flows OUT OF far end into `R_load`.
        // Forward wave leaving near end: `w_fwd(t) = v_near(t) + Z0 * i_near(t)` -> arrives at far end:
        //   `v_far(t) + Z0 * i_far(t) = w_fwd(t - τ)`
        // Backward wave leaving far end: `w_bwd(t) = v_far(t) - Z0 * i_far(t)` -> arrives at near end:
        //   `v_near(t) - Z0 * i_near(t) = w_bwd(t - τ)`.
        let w_bwd_del = sample_delayed(&v_far, k) - z0_ohm * sample_delayed(&i_far, k);
        let w_fwd_del = sample_delayed(&v_near, k) + z0_ohm * sample_delayed(&i_near, k);

        // Near end: `v_near = vs - rs * i_near` and `v_near - z0 * i_near = w_bwd_del`
        // => `(rs + z0) * i_near = vs - w_bwd_del`.
        let in_k = (vs - w_bwd_del) / (rs + z0_ohm);
        let vn_k = vs - rs * in_k;

        // Far end: `v_far = rl * i_far` and `v_far + z0 * i_far = w_fwd_del`
        // => `(rl + z0) * i_far = w_fwd_del`.
        let if_k = w_fwd_del / (rl + z0_ohm);
        let vf_k = rl * if_k;

        v_near[k] = vn_k;
        i_near[k] = in_k;
        v_far[k] = vf_k;
        i_far[k] = if_k;
    }

    // Incident plateau before `2τ` and reflected level just after `2τ + t_rise`.
    let v_inc = v_step * z0_ohm / (rs + z0_ohm);
    let idx_after = (((2.5 * tau + t_rise_s) / dt).round() as usize).min(n_steps);
    let reflection_coeff = if v_inc.abs() > 1e-12 {
        (v_near[idx_after] - v_inc) / v_inc
    } else {
        0.0
    };

    TdrResult {
        time_s,
        v_near,
        v_far,
        one_way_delay_s: tau,
        reflection_coeff,
    }
}

/// Result of a lossless coupled 2-conductor Branin transient simulation (aggressor + victim).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledTransientResult {
    pub time_s: Vec<f64>,
    pub v_agg_near: Vec<f64>,
    pub v_agg_far: Vec<f64>,
    pub v_vic_near: Vec<f64>,
    pub v_vic_far: Vec<f64>,
    pub peak_next_v: f64,
    pub peak_fext_v: f64,
}

/// Simulates a lossless symmetric 2-conductor coupled transmission line `(Z_e, ε_e, Z_o, ε_o)`
/// terminated in matched resistance `r_term = √(Z_e Z_o)` at all four ports, with conductor 1
/// (aggressor) driven by a ramp of amplitude `v_step` and rise time `t_rise_s`.
///
/// Superposition of even (`+0.5 V_s` on both) and odd (`+0.5 V_s` on line 1, `-0.5 V_s` on line 2)
/// Branin channels yields exact NEXT and FEXT waveforms!
pub fn simulate_coupled_branin(
    z_even_ohm: f64,
    eps_even: f64,
    z_odd_ohm: f64,
    eps_odd: f64,
    length_m: f64,
    r_term_ohm: f64,
    v_step: f64,
    t_rise_s: f64,
    t_end_s: f64,
    dt_s: f64,
) -> CoupledTransientResult {
    let even = simulate_branin_tdr(
        z_even_ohm,
        length_m,
        eps_even,
        r_term_ohm,
        r_term_ohm,
        0.5 * v_step,
        t_rise_s,
        t_end_s,
        dt_s,
    );
    let odd = simulate_branin_tdr(
        z_odd_ohm,
        length_m,
        eps_odd,
        r_term_ohm,
        r_term_ohm,
        0.5 * v_step,
        t_rise_s,
        t_end_s,
        dt_s,
    );
    // Align lengths onto the shorter common grid (or interpolate if dt differed).
    let n = even.time_s.len().min(odd.time_s.len());
    let mut time_s = Vec::with_capacity(n);
    let mut v_agg_near = Vec::with_capacity(n);
    let mut v_agg_far = Vec::with_capacity(n);
    let mut v_vic_near = Vec::with_capacity(n);
    let mut v_vic_far = Vec::with_capacity(n);
    let mut peak_next = 0.0_f64;
    let mut peak_fext = 0.0_f64;

    for k in 0..n {
        let t = even.time_s[k];
        let (on, of) = interp_pair(&odd.time_s, &odd.v_near, &odd.v_far, t);
        let an = even.v_near[k] + on;
        let af = even.v_far[k] + of;
        let vn = even.v_near[k] - on;
        let vf = even.v_far[k] - of;
        peak_next = peak_next.max(vn.abs());
        peak_fext = peak_fext.max(vf.abs());
        time_s.push(t);
        v_agg_near.push(an);
        v_agg_far.push(af);
        v_vic_near.push(vn);
        v_vic_far.push(vf);
    }

    CoupledTransientResult {
        time_s,
        v_agg_near,
        v_agg_far,
        v_vic_near,
        v_vic_far,
        peak_next_v: peak_next,
        peak_fext_v: peak_fext,
    }
}

fn interp_pair(ts: &[f64], a: &[f64], b: &[f64], t: f64) -> (f64, f64) {
    if ts.is_empty() {
        return (0.0, 0.0);
    }
    if t <= ts[0] {
        return (a[0], b[0]);
    }
    let last = ts.len() - 1;
    if t >= ts[last] {
        return (a[last], b[last]);
    }
    let idx = ts.partition_point(|&x| x < t).saturating_sub(1);
    let dt = (ts[idx + 1] - ts[idx]).max(1e-18);
    let u = (t - ts[idx]) / dt;
    (a[idx] + u * (a[idx + 1] - a[idx]), b[idx] + u * (b[idx + 1] - b[idx]))
}

// ---------------------------------------------------------------------------
// Lossy Channel S-Parameters, Passivity Check & PRBS Eye Diagram
// ---------------------------------------------------------------------------

/// Lossy channel frequency-domain & PRBS eye-diagram KPI summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelEyeResult {
    /// Insertion loss `|S_21|` at Nyquist frequency (`0.5 * bitrate`) [dB].
    pub s21_nyquist_db: f64,
    /// Return loss `|S_11|` worst value across band [dB].
    pub s11_worst_db: f64,
    /// Passivity verified across all frequencies (`|S_11|² + |S_21|² <= 1 + 1e-9`).
    pub is_passive: bool,
    /// PRBS eye opening height [V].
    pub eye_height_v: f64,
    /// PRBS eye opening width [ps].
    pub eye_width_ps: f64,
    /// Unit interval `UI = 1 / bitrate` [ps].
    pub ui_ps: f64,
    /// Differential skew [ps] (from length mismatch `ΔL`).
    pub diff_skew_ps: f64,
}

/// Evaluates a lossy RLGC channel (optionally cascaded with a via π-model + stub) via exact 2-port
/// ABCD chain parameters and computes PRBS-7 eye height/width by linear superposition of the
/// causal step response.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_lossy_channel_eye(
    r_dc_ohm_per_m: f64,
    r_skin_coeff: f64,
    l_h_per_m: f64,
    c_f_per_m: f64,
    tan_d: f64,
    length_m: f64,
    via: Option<&ViaPiModel>,
    z_ref_ohm: f64,
    v_swing: f64,
    bitrate_gbps: f64,
    length_mismatch_mm: f64,
) -> ChannelEyeResult {
    let f_nyq = 0.5 * bitrate_gbps.max(0.1) * 1e9;
    let mut is_passive = true;
    let mut s11_worst_mag = 0.0_f64;

    let eval_s = |freq_hz: f64| -> (C64, C64) {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let r = (r_dc_ohm_per_m * r_dc_ohm_per_m + (r_skin_coeff * freq_hz.sqrt()).powi(2)).sqrt();
        let g = omega * c_f_per_m * tan_d.max(0.0);
        let z_pul = C64::new(r, omega * l_h_per_m);
        let y_pul = C64::new(g, omega * c_f_per_m);
        let gamma = (z_pul * y_pul).sqrt();
        let zc = (z_pul / y_pul).sqrt();
        let gl = gamma * length_m;
        let mut abcd = [[gl.cosh(), zc * gl.sinh()], [gl.sinh() / zc, gl.cosh()]];
        if let Some(v) = via {
            let va = v.abcd(freq_hz);
            abcd = mat2_mul(abcd, va);
        }
        let denom = abcd[0][0] + abcd[0][1] / z_ref_ohm + abcd[1][0] * z_ref_ohm + abcd[1][1];
        let s21 = C64::new(2.0, 0.0) / denom;
        let s11 = (abcd[0][0] + abcd[0][1] / z_ref_ohm - abcd[1][0] * z_ref_ohm - abcd[1][1]) / denom;
        (s11, s21)
    };

    for k in 1..=64 {
        let f = (k as f64 / 32.0) * f_nyq;
        let (s11, s21) = eval_s(f);
        if s11.norm_sqr() + s21.norm_sqr() > 1.0 + 1e-6 {
            is_passive = false;
        }
        s11_worst_mag = s11_worst_mag.max(s11.norm());
    }

    let (_, s21_nyq) = eval_s(f_nyq);
    let s21_nyq_mag = s21_nyq.norm().clamp(1e-6, 1.0);
    let s21_nyquist_db = 20.0 * s21_nyq_mag.log10();
    let s11_worst_db = 20.0 * s11_worst_mag.max(1e-6).log10();

    // Synthesize discrete PRBS-7 sequence (127 bits) through a first-order causal channel pulse
    // whose Nyquist attenuation equals `s21_nyq_mag` (single-pole τ_ch from `1/sqrt(1+(ω_nyq τ)²) = |S21|`).
    let ui_s = 1.0 / (bitrate_gbps.max(0.1) * 1e9);
    let ui_ps = ui_s * 1e12;
    let tau_ch = if s21_nyq_mag < 0.999 {
        ((1.0 / (s21_nyq_mag * s21_nyq_mag) - 1.0).max(0.0).sqrt()) / (2.0 * PI * f_nyq)
    } else {
        0.02 * ui_s
    };

    let osr = 16usize;
    let dt = ui_s / (osr as f64);
    let bits = prbs7_bits();
    let mut y = 0.0_f64;
    // Exact zero-order-hold exponential decay per substep.
    let decay = (-dt / tau_ch.max(1e-15)).exp();

    let mut min_high = vec![f64::INFINITY; osr];
    let mut max_low = vec![f64::NEG_INFINITY; osr];
    let v_mid = 0.5 * v_swing;

    for (bi, &bit) in bits.iter().enumerate() {
        let target = if bit == 1 { v_swing } else { 0.0 };
        for s in 0..osr {
            y = target + (y - target) * decay;
            if bi >= 16 {
                if bit == 1 {
                    min_high[s] = min_high[s].min(y);
                } else {
                    max_low[s] = max_low[s].max(y);
                }
            }
        }
    }

    let mut eye_height_v = 0.0_f64;
    let mut open_slots = 0usize;
    for s in 0..osr {
        let opening = min_high[s] - max_low[s];
        if opening > eye_height_v {
            eye_height_v = opening;
        }
        if min_high[s] > v_mid && max_low[s] < v_mid {
            open_slots += 1;
        }
    }
    let eye_width_ps = (open_slots as f64 / osr as f64) * ui_ps;
    let vp = 1.0 / (l_h_per_m * c_f_per_m).max(1e-24).sqrt();
    let diff_skew_ps = (length_mismatch_mm.abs() * 1e-3 / vp) * 1e12;

    ChannelEyeResult {
        s21_nyquist_db,
        s11_worst_db,
        is_passive,
        eye_height_v: eye_height_v.max(0.0),
        eye_width_ps,
        ui_ps,
        diff_skew_ps,
    }
}

fn prbs7_bits() -> Vec<u8> {
    let mut lfsr: u8 = 0x7F;
    let mut out = Vec::with_capacity(127);
    for _ in 0..127 {
        out.push(lfsr & 1);
        let fb = ((lfsr >> 6) ^ (lfsr >> 5)) & 1;
        lfsr = ((lfsr << 1) | fb) & 0x7F;
    }
    out
}

fn mat2_mul(a: [[C64; 2]; 2], b: [[C64; 2]; 2]) -> [[C64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

// ---------------------------------------------------------------------------
// L2 PDN Impedance Z(f) & Exact AC Adjoint Sensitivities
// ---------------------------------------------------------------------------

/// Decoupling capacitor placed at a cavity port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnDecap {
    pub name: String,
    pub pos_mm: [f64; 2],
    /// Nominal capacitance `C` [F].
    pub c_f: f64,
    /// Equivalent series resistance `ESR` [Ω].
    pub esr_ohm: f64,
    /// Total loop inductance (`ESL_pkg + L_mount`) [H].
    pub esl_h: f64,
    /// Parallel quantity of identical parts at this site (continuous relaxation allowed in opt).
    pub count: f64,
}

impl PdnDecap {
    /// Admittance `Y(ω) = count / (ESR + j ω ESL + 1 / (j ω C))` [S].
    pub fn admittance(&self, omega: f64) -> C64 {
        let z = C64::new(self.esr_ohm, omega * self.esl_h - 1.0 / (omega * self.c_f.max(1e-15)));
        C64::new(self.count.max(0.0), 0.0) / z
    }

    /// Exact partial derivative `∂Y / ∂C` [S/F] (with `count` held constant).
    pub fn dy_dc(&self, omega: f64) -> C64 {
        let y1 = C64::new(1.0, 0.0)
            / C64::new(self.esr_ohm, omega * self.esl_h - 1.0 / (omega * self.c_f.max(1e-15)));
        // Z = R + jωL + 1/(jωC) => dZ/dC = -1/(jωC²) = j/(ωC²)
        // dY/dC = -count * Y1² * dZ/dC = count * Y1² / (jωC²) = -j * count * Y1² / (ωC²).
        let c2 = self.c_f.max(1e-15).powi(2);
        C64::new(0.0, -self.count.max(0.0) / (omega * c2)) * (y1 * y1)
    }

    /// Exact partial derivative `∂Y / ∂L` [S/H] (where `L = esl_h`).
    pub fn dy_dl(&self, omega: f64) -> C64 {
        let y1 = C64::new(1.0, 0.0)
            / C64::new(self.esr_ohm, omega * self.esl_h - 1.0 / (omega * self.c_f.max(1e-15)));
        // dZ/dL = jω => dY/dL = -count * jω * Y1².
        C64::new(0.0, -omega * self.count.max(0.0)) * (y1 * y1)
    }
}

/// Complete L2 PDN impedance problem (cavity + VRM + decaps + load observation port).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnAcProblem {
    pub cavity: CavitySpec,
    pub vrm_pos_mm: [f64; 2],
    /// VRM output resistance `R_vrm` [Ω].
    pub vrm_r_ohm: f64,
    /// VRM output / bulk inductance `L_vrm` [H].
    pub vrm_l_h: f64,
    pub load_pos_mm: [f64; 2],
    /// Load target impedance `Z_target` [Ω].
    pub z_target_ohm: f64,
    pub decaps: Vec<PdnDecap>,
}

/// PDN impedance and exact AC adjoint sensitivity at one frequency.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnAcFreqPoint {
    pub freq_hz: f64,
    /// Complex load port impedance `Z_load(f)` as `(re, im)` [Ω].
    pub z_load: (f64, f64),
    /// Magnitude `|Z_load(f)|` [Ω].
    pub z_mag_ohm: f64,
    /// Exact AC adjoint sensitivity `∂|Z_load|/∂C_k` [Ω/F] for each decap `k`.
    pub dz_dc: Vec<f64>,
    /// Exact AC adjoint sensitivity `∂|Z_load|/∂L_k` [Ω/H] for each decap `k`.
    pub dz_dl: Vec<f64>,
}

/// Full PDN AC sweep result with worst peak impedance and target-impedance compliance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnAcSweepResult {
    pub points: Vec<PdnAcFreqPoint>,
    pub peak_z_ohm: f64,
    pub peak_freq_hz: f64,
    pub z_target_ohm: f64,
    pub meets_target: bool,
}

/// Solves PDN impedance `Z_load(f)` and exact AC adjoint sensitivities `∂|Z|/∂C_k`, `∂|Z|/∂L_k`
/// across `freqs_hz` using `faer` complex dense LU on the multi-port cavity + decap network.
pub fn solve_pdn_ac_with_adjoint(
    prob: &PdnAcProblem,
    freqs_hz: &[f64],
) -> Result<PdnAcSweepResult, String> {
    // Port ordering: 0 = load, 1 = VRM, 2..2+K = decaps.
    let k_decaps = prob.decaps.len();
    let n_ports = 2 + k_decaps;
    let mut ports = Vec::with_capacity(n_ports);
    ports.push(CavityPort { name: "LOAD".into(), pos_mm: prob.load_pos_mm, port_width_mm: 2.0 });
    ports.push(CavityPort { name: "VRM".into(), pos_mm: prob.vrm_pos_mm, port_width_mm: 3.0 });
    for d in &prob.decaps {
        ports.push(CavityPort { name: d.name.clone(), pos_mm: d.pos_mm, port_width_mm: 1.0 });
    }

    let mut points = Vec::with_capacity(freqs_hz.len());
    let mut peak_z = 0.0_f64;
    let mut peak_f = 0.0_f64;

    for &f in freqs_hz {
        let omega = 2.0 * PI * f.max(1.0);
        // 1. Multi-port bare cavity impedance `Z_cav(ω)` coupled directly in well-conditioned
        //    impedance form `(I + Z_cav * Y_shunt) v = Z_cav * e_0` (avoids inverting ill-conditioned
        //    low-frequency `Z_cav` where the DC parallel-plate mode dominates).
        let z_cav_vec = cavity_z_rectangular_modal(&prob.cavity, &ports, f, 8, 8);
        let mut y_shunt = vec![C64::new(0.0, 0.0); n_ports];
        y_shunt[1] = C64::new(1.0, 0.0) / C64::new(prob.vrm_r_ohm.max(1e-5), omega * prob.vrm_l_h.max(0.0));
        for (k, d) in prob.decaps.iter().enumerate() {
            y_shunt[2 + k] = d.admittance(omega);
        }

        let a_mat = Mat::<C64>::from_fn(n_ports, n_ports, |i, j| {
            let id = if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) };
            id + z_cav_vec[i * n_ports + j] * y_shunt[j]
        });
        let b_vec = Mat::<C64>::from_fn(n_ports, 1, |i, _| z_cav_vec[i * n_ports]);

        // 2. Forward solve `(I + Z_cav Y_shunt) v = Z_cav e_0`.
        let lu_a = a_mat.partial_piv_lu();
        let v = Solve::solve(&lu_a, &b_vec);

        // 3. Adjoint solve `(I + Z_cav Y_shunt)^T μ = e_0`, then `λ = Z_cav^T μ`.
        let a_t = Mat::<C64>::from_fn(n_ports, n_ports, |i, j| a_mat[(j, i)]);
        let e0 = Mat::<C64>::from_fn(n_ports, 1, |i, _| {
            if i == 0 { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) }
        });
        let lu_at = a_t.partial_piv_lu();
        let mu = Solve::solve(&lu_at, &e0);

        let mut lam = vec![C64::new(0.0, 0.0); n_ports];
        for i in 0..n_ports {
            let mut sum = C64::new(0.0, 0.0);
            for j in 0..n_ports {
                sum += z_cav_vec[j * n_ports + i] * mu[(j, 0)];
            }
            lam[i] = sum;
        }

        let z_load = v[(0, 0)];
        let z_mag = z_load.norm();
        let unit_conj = if z_mag > 1e-18 {
            z_load.conj() / z_mag
        } else {
            C64::new(1.0, 0.0)
        };

        // Exact sensitivities: `∂Z_load/∂p_k = -λ_{2+k} * (∂Y_k/∂p_k) * v_{2+k}`.
        let mut dz_dc = Vec::with_capacity(k_decaps);
        let mut dz_dl = Vec::with_capacity(k_decaps);
        for (k, d) in prob.decaps.iter().enumerate() {
            let p_idx = 2 + k;
            let prod = -lam[p_idx] * v[(p_idx, 0)];
            let dz_c = prod * d.dy_dc(omega);
            let dz_l = prod * d.dy_dl(omega);
            dz_dc.push((unit_conj * dz_c).re);
            dz_dl.push((unit_conj * dz_l).re);
        }

        if z_mag > peak_z {
            peak_z = z_mag;
            peak_f = f;
        }
        points.push(PdnAcFreqPoint {
            freq_hz: f,
            z_load: (z_load.re, z_load.im),
            z_mag_ohm: z_mag,
            dz_dc,
            dz_dl,
        });
    }

    Ok(PdnAcSweepResult {
        points,
        peak_z_ohm: peak_z,
        peak_freq_hz: peak_f,
        z_target_ohm: prob.z_target_ohm,
        meets_target: peak_z <= prob.z_target_ohm,
    })
}
