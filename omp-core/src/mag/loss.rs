//! Core loss separation models (Steinmetz, iGSE, Bertotti 3-term) and scalar Jiles–Atherton
//! magnetic hysteresis with $\delta_M$ minor-loop protection.
//!
//! All quantities are in SI units: $B$ [T], $H$ [A/m], $M$ [A/m], $f$ [Hz], $t$ [s],
//! volumetric power loss density $p$ [W/m³].

use super::MU0;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Core loss model specification for laminated steels, ferrites, and magnetic cores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum CoreLossModel {
    #[default]
    None,
    /// Classic Steinmetz / iGSE: $p = k_s f^\alpha B_{\text{pk}}^\beta$ [W/m³].
    Steinmetz { ks: f64, alpha: f64, beta: f64 },
    /// Bertotti 3-term separation: $p = k_h f B_{\text{pk}}^\alpha + k_c (f B_{\text{pk}})^2 + k_e (f B_{\text{pk}})^{1.5}$ [W/m³].
    Bertotti { kh: f64, kc: f64, ke: f64, alpha: f64 },
}

impl CoreLossModel {
    /// Evaluates steady-state sinusoidal volumetric core loss density [W/m³] at frequency `freq_hz`
    /// and peak flux density `b_pk` [T].
    pub fn eval_sinusoidal(&self, freq_hz: f64, b_pk: f64) -> f64 {
        match *self {
            CoreLossModel::None => 0.0,
            CoreLossModel::Steinmetz { ks, alpha, beta } => steinmetz_power_density(ks, alpha, beta, freq_hz, b_pk),
            CoreLossModel::Bertotti { kh, kc, ke, alpha } => bertotti_power_density(kh, kc, ke, alpha, freq_hz, b_pk),
        }
    }

    /// Evaluates cycle-averaged volumetric core loss density [W/m³] for an arbitrary waveform `b(t)`.
    pub fn eval_waveform(&self, t: &[f64], b: &[f64]) -> f64 {
        match *self {
            CoreLossModel::None => 0.0,
            CoreLossModel::Steinmetz { ks, alpha, beta } => igse_waveform_power_density(ks, alpha, beta, t, b),
            CoreLossModel::Bertotti { kh, kc, ke, alpha } => {
                let (ph, pc, pe) = bertotti_waveform_power_density(kh, kc, ke, alpha, t, b);
                ph + pc + pe
            }
        }
    }
}

/// Lanczos approximation for $\ln \Gamma(z)$ ($z > 0$).
fn ln_gamma(z: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Exact cycle average $\frac{1}{2\pi}\int_0^{2\pi} |\cos\theta|^\alpha\, d\theta = \frac{1}{\sqrt{\pi}}\frac{\Gamma((\alpha+1)/2)}{\Gamma(\alpha/2 + 1)}$.
#[inline]
fn mean_abs_cos_pow(alpha: f64) -> f64 {
    let lg = ln_gamma(0.5 * (alpha + 1.0)) - ln_gamma(0.5 * alpha + 1.0);
    lg.exp() / PI.sqrt()
}

/// Classic Steinmetz power loss density $p = k_s f^\alpha B_{\text{pk}}^\beta$ [W/m³].
pub fn steinmetz_power_density(ks: f64, alpha: f64, beta: f64, freq_hz: f64, b_pk: f64) -> f64 {
    if freq_hz <= 0.0 || b_pk <= 0.0 || ks <= 0.0 {
        return 0.0;
    }
    ks * freq_hz.powf(alpha) * b_pk.powf(beta)
}

/// Improved Generalized Steinmetz Equation (iGSE) constant $k_i$ calibrated to match classic
/// Steinmetz $(k_s, \alpha, \beta)$ on sinusoidal excitation (Venkatachalam et al., PESC 2002):
/// $$k_i = \frac{k_s}{(2\pi)^{\alpha - 1} \int_0^{2\pi} |\cos\theta|^\alpha\, 2^{\beta - \alpha}\, d\theta}.$$
pub fn igse_constant(ks: f64, alpha: f64, beta: f64) -> f64 {
    if ks <= 0.0 {
        return 0.0;
    }
    let c_alpha = mean_abs_cos_pow(alpha);
    ks / ((2.0 * PI).powf(alpha) * 2.0f64.powf(beta - alpha) * c_alpha)
}

/// Classical lamination eddy-current coefficient $k_c = \frac{\pi^2 \sigma d^2}{6}$ for Bertotti separation.
pub fn lamination_kc(sigma: f64, thickness_m: f64) -> f64 {
    (PI * PI / 6.0) * sigma.max(0.0) * thickness_m.max(0.0).powi(2)
}

/// Bertotti 3-term sinusoidal power loss density [W/m³]:
/// $$p_{\text{fe}} = k_h f B_{\text{pk}}^\alpha + k_c (f B_{\text{pk}})^2 + k_e (f B_{\text{pk}})^{1.5}.$$
pub fn bertotti_power_density(kh: f64, kc: f64, ke: f64, alpha: f64, freq_hz: f64, b_pk: f64) -> f64 {
    let (ph, pc, pe) = bertotti_separated(kh, kc, ke, alpha, freq_hz, b_pk);
    ph + pc + pe
}

/// Separated Bertotti components `(p_hyst, p_eddy, p_excess)` [W/m³].
pub fn bertotti_separated(kh: f64, kc: f64, ke: f64, alpha: f64, freq_hz: f64, b_pk: f64) -> (f64, f64, f64) {
    if freq_hz <= 0.0 || b_pk <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let ph = kh.max(0.0) * freq_hz * b_pk.powf(alpha);
    let fb = freq_hz * b_pk;
    let pc = kc.max(0.0) * fb * fb;
    let pe = ke.max(0.0) * fb.powf(1.5);
    (ph, pc, pe)
}

/// Instantaneous classical eddy + excess Bertotti power loss density [W/m³] given $dB/dt$ [T/s]:
/// $$p_{c+e}(t) = \frac{k_c}{2\pi^2} \left(\frac{dB}{dt}\right)^2 + \frac{k_e}{(2\pi)^{1.5} c_{1.5}} \left|\frac{dB}{dt}\right|^{1.5}.$$
pub fn bertotti_instantaneous_eddy_excess(kc: f64, ke: f64, db_dt: f64) -> f64 {
    let c15 = mean_abs_cos_pow(1.5);
    let denom_e = (2.0 * PI).powf(1.5) * c15;
    let pc = (kc.max(0.0) / (2.0 * PI * PI)) * db_dt * db_dt;
    let pe = (ke.max(0.0) / denom_e) * db_dt.abs().powf(1.5);
    pc + pe
}

/// Instantaneous improved Generalized Steinmetz Equation (iGSE) volumetric power loss density
/// [W/m³] (Venkatachalam et al., IEEE PESC 2002):
/// $$p_{\text{iGSE}}(t) = k_i \left|\frac{dB}{dt}\right|^\alpha (\Delta B)^{\beta - \alpha},$$
/// where $k_i = \text{igse\_constant}(k_s, \alpha, \beta)$ and $\Delta B$ [T] is the active loop
/// peak-to-peak flux density swing. For a sinusoidal waveform $B(t) = B_{\text{pk}}\sin(2\pi f t)$,
/// $\Delta B = 2 B_{\text{pk}}$ and the cycle average equals $k_s f^\alpha B_{\text{pk}}^\beta$
/// identically. For rate-independent Bertotti hysteresis ($p_h = k_h f B_{\text{pk}}^\alpha$),
/// pass `(ks = kh, alpha = 1.0, beta = alpha)`.
pub fn igse_instantaneous(ks: f64, alpha: f64, beta: f64, db_dt: f64, delta_b: f64) -> f64 {
    if ks <= 0.0 || delta_b <= 0.0 {
        return 0.0;
    }
    let rate = db_dt.abs();
    if rate <= 0.0 {
        return 0.0;
    }
    let ki = igse_constant(ks, alpha, beta);
    ki * rate.powf(alpha) * delta_b.powf(beta - alpha)
}

/// Causal rainflow turning-point tracker supplying the active loop swing $\Delta B$ [T] at each
/// transient time step for instantaneous iGSE (Steinmetz) and Bertotti hysteresis core loss.
///
/// Supports non-mutating [`IgseLoopTracker::trial_delta_b`] queries during Newton iterations and
/// committed updates via [`IgseLoopTracker::commit`] on accepted steps.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IgseLoopTracker {
    initialized: bool,
    b_start: f64,
    b_prev: f64,
    dir: i8,
    ext_stack: Vec<f64>,
    last_half_swing: f64,
    has_completed_half: bool,
}

impl IgseLoopTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes or resets the tracker at a static / initial flux density `b0` [T].
    pub fn reset(&mut self, b0: f64) {
        self.initialized = true;
        self.b_start = b0;
        self.b_prev = b0;
        self.dir = 0;
        self.ext_stack.clear();
        self.last_half_swing = 0.0;
        self.has_completed_half = false;
    }

    #[inline]
    fn first_peak_swing(&self, b_turn: f64) -> f64 {
        let span = (b_turn - self.b_start).abs();
        // Symmetric excitation starting near zero reaches +B_pk at T/4 (half of peak-to-peak 2*B_pk),
        // whereas cosine-like excitation starting at +B_pk reaches -B_pk at T/2 (already full 2*B_pk).
        if self.b_start.abs() < 0.25 * b_turn.abs() { 2.0 * span } else { span }
    }

    /// Non-mutating estimate of the active peak-to-peak flux density swing $\Delta B$ [T] for a
    /// trial flux density `b_next` [T] at the end of the current step.
    pub fn trial_delta_b(&self, b_next: f64) -> f64 {
        if !self.initialized {
            return 2.0 * b_next.abs();
        }
        let db = b_next - self.b_prev;
        if db.abs() <= 1e-18 {
            return self.last_half_swing;
        }
        let new_dir: i8 = if db > 0.0 { 1 } else { -1 };
        if self.dir != 0 && new_dir != self.dir {
            let b_turn = self.b_prev;
            let half = if let Some(&prev_ext) = self.ext_stack.last() {
                (b_turn - prev_ext).abs()
            } else {
                self.first_peak_swing(b_turn)
            };
            half.max((b_next - b_turn).abs())
        } else if let Some(&last_ext) = self.ext_stack.last() {
            let cur = (b_next - last_ext).abs();
            if self.has_completed_half { self.last_half_swing.max(cur) } else { self.last_half_swing.max(cur) }
        } else {
            let span = (b_next - self.b_start).abs();
            let est = if self.b_start.abs() < 0.25 * b_next.abs() { 2.0 * span } else { span };
            est.max(self.last_half_swing)
        }
    }

    /// Commits an accepted flux density `b_next` [T], updating the turning-point rainflow stack.
    pub fn commit(&mut self, b_next: f64) {
        if !self.initialized {
            self.reset(b_next);
            return;
        }
        let db = b_next - self.b_prev;
        if db.abs() <= 1e-15 {
            self.b_prev = b_next;
            return;
        }
        let new_dir: i8 = if db > 0.0 { 1 } else { -1 };
        if self.dir != 0 && new_dir != self.dir {
            let b_turn = self.b_prev;
            if let Some(&prev_ext) = self.ext_stack.last() {
                self.last_half_swing = (b_turn - prev_ext).abs();
                self.has_completed_half = true;
            } else {
                self.last_half_swing = self.first_peak_swing(b_turn);
            }
            self.ext_stack.push(b_turn);
            while self.ext_stack.len() >= 4 {
                let m = self.ext_stack.len();
                let s0 = (self.ext_stack[m - 3] - self.ext_stack[m - 4]).abs();
                let s1 = (self.ext_stack[m - 2] - self.ext_stack[m - 3]).abs();
                let s2 = (self.ext_stack[m - 1] - self.ext_stack[m - 2]).abs();
                if s1 <= s0 && s1 <= s2 {
                    self.ext_stack.remove(m - 2);
                    self.ext_stack.remove(m - 3);
                    let n = self.ext_stack.len();
                    if n >= 2 {
                        self.last_half_swing = (self.ext_stack[n - 1] - self.ext_stack[n - 2]).abs();
                    }
                } else {
                    break;
                }
            }
            if self.ext_stack.len() > 64 {
                let drop_n = self.ext_stack.len() - 64;
                self.ext_stack.drain(0..drop_n);
            }
        }
        self.dir = new_dir;
        self.b_prev = b_next;
    }
}

/// Assigns effective loop swing $\Delta B_k$ to every sample interval $[t_k, t_{k+1}]$ via
/// rainflow minor-loop decomposition (Venkatachalam et al., PESC 2002), guaranteeing each time
/// interval is integrated exactly once.
fn step_loop_swings(b: &[f64]) -> Vec<f64> {
    let n = b.len();
    if n < 2 {
        return vec![];
    }
    let mut b_min = f64::INFINITY;
    let mut b_max = f64::NEG_INFINITY;
    for &bv in b {
        b_min = b_min.min(bv);
        b_max = b_max.max(bv);
    }
    let global_pp = (b_max - b_min).max(0.0);
    let mut step_db = vec![global_pp; n - 1];

    // Collect turning point indices (always keep 0 and n-1)
    let mut ext = vec![0usize];
    for i in 1..n - 1 {
        let d0 = b[i] - b[i - 1];
        let d1 = b[i + 1] - b[i];
        if (d0 >= 0.0 && d1 < 0.0) || (d0 <= 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 <= 0.0) || (d0 < 0.0 && d1 >= 0.0) {
            if let Some(&last) = ext.last()
                && (b[i] - b[last]).abs() > 0.0
            {
                ext.push(i);
            }
        }
    }
    if *ext.last().unwrap() != n - 1 {
        ext.push(n - 1);
    }
    if ext.len() < 4 {
        return step_db;
    }

    let mut stack: Vec<usize> = Vec::with_capacity(ext.len());
    for idx in ext {
        stack.push(idx);
        while stack.len() >= 4 {
            let m = stack.len();
            let (i0, i1, i2, i3) = (stack[m - 4], stack[m - 3], stack[m - 2], stack[m - 1]);
            let s0 = (b[i1] - b[i0]).abs();
            let s1 = (b[i2] - b[i1]).abs();
            let s2 = (b[i3] - b[i2]).abs();
            if s1 <= s0 && s1 <= s2 && s1 > 0.0 {
                let lo_b = b[i1].min(b[i2]);
                let hi_b = b[i1].max(b[i2]);
                for d in &mut step_db[i1..i2] {
                    *d = (*d).min(s1);
                }
                for k in i2..i3 {
                    let b_mid = 0.5 * (b[k] + b[k + 1]);
                    if b_mid >= lo_b && b_mid <= hi_b {
                        step_db[k] = step_db[k].min(s1);
                    }
                }
                stack.remove(m - 2);
                stack.remove(m - 3);
            } else {
                break;
            }
        }
    }
    step_db
}

/// Evaluates iGSE cycle-averaged volumetric core loss density [W/m³] on an arbitrary waveform `(t, b)`.
pub fn igse_waveform_power_density(ks: f64, alpha: f64, beta: f64, t: &[f64], b: &[f64]) -> f64 {
    if t.len() < 2 || t.len() != b.len() || ks <= 0.0 {
        return 0.0;
    }
    let total_t = t[t.len() - 1] - t[0];
    if total_t <= 0.0 {
        return 0.0;
    }
    let ki = igse_constant(ks, alpha, beta);
    let step_db = step_loop_swings(b);
    let mut energy_density = 0.0;
    for k in 0..t.len() - 1 {
        let dt = t[k + 1] - t[k];
        let db_loop = step_db[k];
        if dt <= 0.0 || db_loop <= 0.0 {
            continue;
        }
        let db_dt = (b[k + 1] - b[k]).abs() / dt;
        energy_density += ki * db_loop.powf(beta - alpha) * db_dt.powf(alpha) * dt;
    }
    energy_density / total_t
}

/// Evaluates time-averaged Bertotti 3-term core loss components `(p_hyst, p_eddy, p_excess)` [W/m³]
/// on an arbitrary waveform `(t, b)`.
pub fn bertotti_waveform_power_density(kh: f64, kc: f64, ke: f64, alpha: f64, t: &[f64], b: &[f64]) -> (f64, f64, f64) {
    if t.len() < 2 || t.len() != b.len() {
        return (0.0, 0.0, 0.0);
    }
    let total_t = t[t.len() - 1] - t[0];
    if total_t <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    // Hysteresis via iGSE with Steinmetz parameters (ks = kh, alpha_t = 1.0, beta_t = alpha)
    let ph = igse_waveform_power_density(kh.max(0.0), 1.0, alpha, t, b);

    let c15 = mean_abs_cos_pow(1.5);
    let denom_e = (2.0 * PI).powf(1.5) * c15;
    let mut ec = 0.0;
    let mut ee = 0.0;
    for k in 0..t.len() - 1 {
        let dt = t[k + 1] - t[k];
        if dt <= 0.0 {
            continue;
        }
        let db_dt = (b[k + 1] - b[k]) / dt;
        ec += db_dt * db_dt * dt;
        ee += db_dt.abs().powf(1.5) * dt;
    }
    let pc = (kc.max(0.0) / (2.0 * PI * PI)) * (ec / total_t);
    let pe = (ke.max(0.0) / denom_e) * (ee / total_t);
    (ph, pc, pe)
}

/// Isotropic scalar Jiles–Atherton hysteresis model parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JilesAthertonParams {
    /// Saturation magnetization $M_s$ [A/m].
    pub ms: f64,
    /// Langevin anhysteretic shape parameter $a$ [A/m].
    pub a: f64,
    /// Inter-domain mean-field coupling $\alpha$ [-].
    pub alpha: f64,
    /// Domain-wall pinning parameter $k$ [A/m].
    pub k: f64,
    /// Reversible magnetization coefficient $c \in [0, 1)$ [-].
    pub c: f64,
}

impl Default for JilesAthertonParams {
    fn default() -> Self {
        Self::silicon_steel()
    }
}

impl JilesAthertonParams {
    /// Typical non-oriented silicon electrical steel parameters.
    pub fn silicon_steel() -> Self {
        Self { ms: 1.55e6, a: 220.0, alpha: 5.0e-4, k: 160.0, c: 0.20 }
    }

    /// Typical MnZn power ferrite parameters.
    pub fn ferrite() -> Self {
        Self { ms: 3.9e5, a: 45.0, alpha: 2.0e-4, k: 25.0, c: 0.25 }
    }
}

/// State of a scalar Jiles–Atherton hysteresis element / Gauss point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JilesAthertonState {
    pub h: f64,
    pub m: f64,
    pub b: f64,
    pub m_irr: f64,
    /// Cumulative dissipated hysteresis energy density $\int \mu_0 H_{\text{pin}}\, dM_{\text{irr}}$ [J/m³].
    pub loss_energy: f64,
    /// Instantaneous hysteresis power density over the last committed step [W/m³].
    pub inst_power_density: f64,
}

#[inline]
fn langevin(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        let x2 = x * x;
        x * (1.0 / 3.0 - x2 / 45.0 + 2.0 * x2 * x2 / 945.0)
    } else if x.abs() > 500.0 {
        x.signum() - 1.0 / x
    } else {
        1.0 / x.tanh() - 1.0 / x
    }
}

#[inline]
fn dlangevin(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        let x2 = x * x;
        1.0 / 3.0 - x2 / 15.0 + 2.0 * x2 * x2 / 189.0
    } else if x.abs() > 350.0 {
        1.0 / (x * x)
    } else {
        let s = x.sinh();
        1.0 / (x * x) - 1.0 / (s * s)
    }
}

/// Inverse Langevin function $\mathcal{L}^{-1}(y)$ for $y \in (-1, 1)$.
#[inline]
fn inv_langevin(y: f64) -> f64 {
    let ay = y.abs();
    if ay == 0.0 {
        return 0.0;
    }
    if ay >= 0.998 {
        let x = 1.0 / (1.0 - ay).max(1e-12);
        return y.signum() * x;
    }
    let mut x = if ay < 1e-3 {
        let y2 = ay * ay;
        3.0 * ay * (1.0 + 0.6 * y2 + (17.0 / 35.0) * y2 * y2)
    } else {
        ay * (3.0 - ay * ay) / (1.0 - ay * ay)
    };
    for _ in 0..10 {
        let f = langevin(x) - ay;
        let df = dlangevin(x);
        if df <= 0.0 {
            break;
        }
        let dx = f / df;
        x = (x - dx).max(0.0);
        if dx.abs() <= 1e-14 * x.max(1.0) {
            break;
        }
    }
    y.signum() * x
}

/// Thermodynamic Jiles–Atherton pinning dissipation density [J/m³] over one constitutive substep:
/// $$\delta q = \mu_0 (1 - c)\,[H_e - H_{\text{an}}(M_{\text{irr}})]\, dM_{\text{irr}} \ge 0.$$
///
/// Because $M = (1 - c) M_{\text{irr}} + c M_{\text{an}}(H_e)$ and $H_{\text{an}}(M_{\text{irr}}) = a\,\mathcal{L}^{-1}(M_{\text{irr}}/M_s)$
/// is single-valued ($\oint H_{\text{an}}(M_{\text{irr}})\,dM_{\text{irr}} = 0$), integrating $\delta q$
/// over any closed loop equals $\mu_0 (1 - c)\oint H_e\,dM_{\text{irr}} = \oint H\,dB$ identically—including
/// when the $\delta_M$ minor-loop switch suppresses $dM_{\text{irr}}$ near field reversals—while remaining
/// strictly non-negative ($\delta q \ge 0$) on every substep.
#[inline]
fn pinning_dissipation(
    p: &JilesAthertonParams,
    c: f64,
    he_start: f64,
    he_end: f64,
    m_irr_start: f64,
    m_irr_end: f64,
) -> f64 {
    let dm_irr = m_irr_end - m_irr_start;
    if dm_irr == 0.0 || p.ms <= 0.0 || p.a <= 0.0 {
        return 0.0;
    }
    let he_mid = 0.5 * (he_start + he_end);
    let m_irr_mid = 0.5 * (m_irr_start + m_irr_end);
    let y = m_irr_mid / p.ms;
    let dq = if y.abs() >= 1.0 - 1e-12 {
        MU0 * (1.0 - c) * p.k.max(0.0) * dm_irr.abs()
    } else {
        let han_mid = p.a * inv_langevin(y);
        MU0 * (1.0 - c) * (he_mid - han_mid) * dm_irr
    };
    dq.max(0.0)
}

impl JilesAthertonState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Differential susceptibility $\frac{dM}{dH}$ with $\delta_M$ minor-loop protection.
    ///
    /// Uses the consistent implicit derivative of $M = (1-c)M_{\text{irr}} + c M_{\text{an}}(H + \alpha M)$:
    /// $$\chi_e = \delta_M \frac{1-c}{k \delta}(M_{\text{an}} - M_{\text{irr}}) + c \frac{dM_{\text{an}}}{dH_e}, \qquad \frac{dM}{dH} = \frac{\chi_e}{1 - \alpha \chi_e}.$$
    pub fn dm_dh(&self, p: &JilesAthertonParams, h: f64, m: f64, dh_sign: f64) -> f64 {
        if dh_sign == 0.0 || p.a <= 0.0 || p.k <= 0.0 {
            return 0.0;
        }
        let delta = if dh_sign > 0.0 { 1.0 } else { -1.0 };
        let c = p.c.clamp(0.0, 0.9999);
        let he = h + p.alpha * m;
        let x = he / p.a;
        let man = p.ms * langevin(x);
        let dman = (p.ms / p.a) * dlangevin(x);
        let mirr = (m - c * man) / (1.0 - c);
        let delta_m = if delta * (man - m) > 0.0 { 1.0 } else { 0.0 };
        let chi_e = (delta_m * (1.0 - c) * (man - mirr) / (p.k * delta) + c * dman).max(0.0);
        let denom = (1.0 - p.alpha * chi_e).max(1e-6);
        chi_e / denom
    }

    /// Commits a pinning-dissipation-tracked step to `h_target` [A/m] over `dt` [s].
    /// Integrates strictly non-negative pinning dissipation
    /// $\delta q = \mu_0 (1 - c)\,[H_e - H_{\text{an}}(M_{\text{irr}})]\,dM_{\text{irr}}$ across
    /// substeps so reversible magnetization energy storage is never counted as heat and closed-cycle
    /// loss matches $\oint H\,dB$ identically.
    pub fn step_h(&mut self, p: &JilesAthertonParams, h_target: f64, dt: f64) {
        let dh_total = h_target - self.h;
        if dh_total.abs() <= 1e-18 {
            self.inst_power_density = 0.0;
            return;
        }
        let n_sub = ((dh_total.abs() / (0.25 * p.k.max(1.0))).ceil() as usize).clamp(1, 256);
        let dh = dh_total / n_sub as f64;
        let c = p.c.clamp(0.0, 0.9999);
        let a_eff = p.a.max(1e-12);
        let mut h = self.h;
        let mut m = self.m;
        let mut m_irr = self.m_irr;
        let mut dq = 0.0;
        for _ in 0..n_sub {
            let k1 = self.dm_dh(p, h, m, dh);
            let k2 = self.dm_dh(p, h + 0.5 * dh, m + 0.5 * dh * k1, dh);
            let dm = dh * k2;
            let he_start = h + p.alpha * m;
            h += dh;
            m += dm;
            let he_end = h + p.alpha * m;
            let man_next = p.ms * langevin(he_end / a_eff);
            let m_irr_next = (m - c * man_next) / (1.0 - c);
            dq += pinning_dissipation(p, c, he_start, he_end, m_irr, m_irr_next);
            m_irr = m_irr_next;
        }
        self.h = h;
        self.m = m;
        self.b = MU0 * (h + m);
        self.m_irr = m_irr;
        self.loss_energy += dq;
        self.inst_power_density = if dt > 0.0 { dq / dt } else { 0.0 };
    }

    /// Inverse flux-driven Jiles–Atherton step: evaluates the state from a trial flux density
    /// `b_target` [T] relative to the committed base state `self`, returning `(next_state, H, dH/dB)`
    /// without mutating `self` (allowing Newton iterations to trial multiple `b_target` values cleanly
    /// before committing the accepted step).
    pub fn trial_b(&self, p: &JilesAthertonParams, b_target: f64, dt: f64) -> (Self, f64, f64) {
        let db_total = b_target - self.b;
        if db_total.abs() <= 1e-18 {
            let dh_db = 1.0 / (MU0 * (1.0 + self.dm_dh(p, self.h, self.m, 1.0)));
            let mut next = *self;
            next.inst_power_density = 0.0;
            return (next, self.h, dh_db);
        }
        let b_scale = MU0 * p.k.max(1.0);
        let n_sub = ((db_total.abs() / (0.25 * b_scale)).ceil() as usize).clamp(1, 256);
        let db = db_total / n_sub as f64;
        let dh_sign = db.signum();
        let c = p.c.clamp(0.0, 0.9999);
        let a_eff = p.a.max(1e-12);

        let mut h = self.h;
        let mut m = self.m;
        let mut m_irr = self.m_irr;
        let mut dq = 0.0;
        let dh_db_at = |hh: f64, mm: f64| -> f64 {
            let chi = self.dm_dh(p, hh, mm, dh_sign);
            1.0 / (MU0 * (1.0 + chi))
        };
        for _ in 0..n_sub {
            let s1 = dh_db_at(h, m);
            let dh1 = db * s1;
            let dm1 = db / MU0 - dh1;
            let s2 = dh_db_at(h + 0.5 * dh1, m + 0.5 * dm1);
            let dh = db * s2;
            let dm = db / MU0 - dh;
            let he_start = h + p.alpha * m;
            h += dh;
            m += dm;
            let he_end = h + p.alpha * m;
            let man_next = p.ms * langevin(he_end / a_eff);
            let m_irr_next = (m - c * man_next) / (1.0 - c);
            dq += pinning_dissipation(p, c, he_start, he_end, m_irr, m_irr_next);
            m_irr = m_irr_next;
        }
        let dh_db = dh_db_at(h, m);
        let next = Self {
            h,
            m,
            b: MU0 * (h + m),
            m_irr,
            loss_energy: self.loss_energy + dq,
            inst_power_density: if dt > 0.0 { dq / dt } else { 0.0 },
        };
        (next, h, dh_db)
    }

    /// Commits a flux-driven step to `b_target` [T] over `dt` [s] and returns `(H, dH/dB)`.
    pub fn step_b(&mut self, p: &JilesAthertonParams, b_target: f64, dt: f64) -> (f64, f64) {
        let (next, h, dh_db) = self.trial_b(p, b_target, dt);
        *self = next;
        (h, dh_db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_igse_matches_steinmetz_and_bertotti_hysteresis_on_sinusoid() {
        let freq = 400.0;
        let b_pk = 0.85;
        let n_per_cyc = 100usize;
        let dt = 1.0 / (freq * n_per_cyc as f64);

        let (ks, alpha, beta) = (50.0, 1.6, 2.1);
        let (kh, alpha_h) = (120.0, 1.8);
        let p_stein_exact = steinmetz_power_density(ks, alpha, beta, freq, b_pk);
        let (p_hyst_exact, _, _) = bertotti_separated(kh, 0.0, 0.0, alpha_h, freq, b_pk);

        for phase in [0.0, 0.5 * PI] {
            let b_at = |k: usize| b_pk * (2.0 * PI * freq * (k as f64) * dt + phase).sin();
            let mut tracker = IgseLoopTracker::new();
            tracker.reset(b_at(0));

            let mut sum_s = 0.0;
            let mut sum_h = 0.0;
            let n_cycles = 4;
            for k in 1..=(n_cycles * n_per_cyc) {
                let b0 = b_at(k - 1);
                let b1 = b_at(k);
                let db_dt = (b1 - b0) / dt;
                let delta_b = tracker.trial_delta_b(b1);
                if k > 2 * n_per_cyc {
                    sum_s += igse_instantaneous(ks, alpha, beta, db_dt, delta_b);
                    sum_h += igse_instantaneous(kh, 1.0, alpha_h, db_dt, delta_b);
                }
                tracker.commit(b1);
            }
            let mean_s = sum_s / (2 * n_per_cyc) as f64;
            let mean_h = sum_h / (2 * n_per_cyc) as f64;
            assert!(
                ((mean_s - p_stein_exact) / p_stein_exact).abs() < 2e-3,
                "phase {phase}: Steinmetz mean {mean_s} vs exact {p_stein_exact}"
            );
            assert!(
                ((mean_h - p_hyst_exact) / p_hyst_exact).abs() < 2e-3,
                "phase {phase}: Bertotti hyst mean {mean_h} vs exact {p_hyst_exact}"
            );
        }
    }
}
