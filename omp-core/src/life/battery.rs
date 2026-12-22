//! Empirical Li-ion capacity fade: cycle fade after Wang et al. (J. Power Sources 196, 2011, LiFePO4
//! cells) and calendar fade of the form of Schmalstieg et al. (J. Power Sources 257, 2014, NMC / LMO
//! cells), advanced step by step for varying current, temperature and voltage.
//!
//! # Equations (T in K, current in A, capacity in Ah)
//! * Cycle fade (Wang 2011): capacity loss $Q_{cyc}\,[\%] = B(c) \exp\left[\frac{-31700 + 370.3\, c}{R T}\right] A_h^{z}$
//!   with $R$ = 8.314 J/(mol K), $z$ = 0.55, $c = |I|/C_{nom}$ the C-rate and $A_h$ the charge throughput [Ah];
//!   $B$ = 31630, 21681, 12934, 15512 at c = 0.5, 2, 6, 10 (linear in c in between, constant outside).
//! * Calendar fade (Schmalstieg 2014 form): $Q_{cal}\,[\%] = 100\,(7.543\, V - 23.75) \cdot 10^6 \exp(-6976/T)\, t_{d}^{0.75}$
//!   with the cell voltage $V$ [V] and the age $t_d$ in days.
//! * Variable conditions: the fade is advanced by the equivalent-age method. At each step the
//!   throughput (age) that would have produced the present loss under the *present* conditions is
//!   inverted from the law, then increased by the step: $A_{h,eq} = (Q/K)^{1/z} + |I|\,dt/3600$,
//!   $Q = K A_{h,eq}^{z}$ (the same for the calendar law with exponent 0.75). Total loss
//!   $Q = Q_{cyc} + Q_{cal}$; the remaining capacity is $C_{nom}(1 - Q/100)$.
//! * End of life: the loss `eol` [%] (default 20 %). For a mission profile repeated `r` times at the
//!   same conditions $Q(r) = Q_{cyc,1} r^{z} + Q_{cal,1} r^{0.75}$, solved for $Q(r) = $ eol.
//!
//! Both laws are fitted to specific cell chemistries; scale factors let a user calibrate them.

/// Gas constant [J/(mol K)].
pub const R_GAS: f64 = 8.314;

/// Wang et al. B(c) table: (C-rate, B).
const WANG_B: [(f64, f64); 4] = [(0.5, 31630.0), (2.0, 21681.0), (6.0, 12934.0), (10.0, 15512.0)];

/// Pre-exponential factor B of the Wang law at C-rate `c`.
pub fn wang_b(c: f64) -> f64 {
    if c <= WANG_B[0].0 {
        return WANG_B[0].1;
    }
    for w in WANG_B.windows(2) {
        if c <= w[1].0 {
            let f = (c - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + f * (w[1].1 - w[0].1);
        }
    }
    WANG_B[3].1
}

/// Coefficient K of $Q_{cyc}[\%] = K A_h^{z}$ at C-rate `c` and temperature `t_k`.
pub fn wang_k(c: f64, t_k: f64) -> f64 {
    wang_b(c) * ((-31700.0 + 370.3 * c) / (R_GAS * t_k)).exp()
}

/// Coefficient of the calendar law $Q_{cal}[\%] = \alpha\, t_d^{0.75}$ at cell voltage `v` [V] and `t_k`.
pub fn calendar_alpha(v: f64, t_k: f64) -> f64 {
    ((7.543 * v - 23.75) * 1.0e6 * (-6976.0 / t_k).exp() * 100.0).max(0.0)
}

/// Settings of the fade model.
#[derive(Clone, Copy, Debug)]
pub struct FadeParams {
    /// nominal capacity [Ah]
    pub cap_ah: f64,
    /// multiplier of the cycle law (calibration)
    pub cycle_scale: f64,
    /// multiplier of the calendar law (calibration)
    pub cal_scale: f64,
    /// exponent of the Ah throughput (0.55)
    pub z_cyc: f64,
    /// exponent of the age (0.75)
    pub z_cal: f64,
    pub calendar: bool,
}

impl FadeParams {
    pub fn new(cap_ah: f64) -> FadeParams {
        FadeParams { cap_ah, cycle_scale: 1.0, cal_scale: 1.0, z_cyc: 0.55, z_cal: 0.75, calendar: true }
    }
}

/// Fade state: capacity losses [%] and the equivalent throughput [Ah] / age [days].
#[derive(Clone, Copy, Debug, Default)]
pub struct FadeState {
    pub q_cyc: f64,
    pub q_cal: f64,
    pub ah_eq: f64,
    pub age_eq_d: f64,
    /// total charge throughput [Ah]
    pub ah_total: f64,
}

impl FadeState {
    /// Total capacity loss [%].
    pub fn loss(&self) -> f64 {
        self.q_cyc + self.q_cal
    }

    /// Advances the state by `dt` [s] at current `i_a` [A], cell temperature `t_k` [K] and voltage `v` [V].
    pub fn step(&mut self, p: &FadeParams, i_a: f64, t_k: f64, v: f64, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        let dah = i_a.abs() * dt / 3600.0;
        if dah > 0.0 {
            let k = wang_k(i_a.abs() / p.cap_ah, t_k) * p.cycle_scale;
            if k > 0.0 {
                self.ah_eq = if self.q_cyc > 0.0 { (self.q_cyc / k).powf(1.0 / p.z_cyc) } else { 0.0 };
                self.ah_eq += dah;
                self.q_cyc = k * self.ah_eq.powf(p.z_cyc);
            }
            self.ah_total += dah;
        }
        if p.calendar {
            let a = calendar_alpha(v, t_k) * p.cal_scale;
            if a > 0.0 {
                self.age_eq_d = if self.q_cal > 0.0 { (self.q_cal / a).powf(1.0 / p.z_cal) } else { 0.0 };
                self.age_eq_d += dt / 86400.0;
                self.q_cal = a * self.age_eq_d.powf(p.z_cal);
            }
        }
    }
}

/// Number of repetitions `r` of a run that lost `q_cyc1` and `q_cal1` [%] (cycle and calendar) until
/// the total loss reaches `eol` [%]: $q_{cyc,1} r^{z} + q_{cal,1} r^{0.75} = eol$. `None` when the
/// run causes no loss.
pub fn repeats_to_eol(q_cyc1: f64, q_cal1: f64, eol: f64, z_cyc: f64, z_cal: f64) -> Option<f64> {
    if !(q_cyc1 + q_cal1 > 0.0) || !(eol > 0.0) {
        return None;
    }
    let f = |r: f64| q_cyc1 * r.powf(z_cyc) + q_cal1 * r.powf(z_cal) - eol;
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    while f(hi) < 0.0 && hi < 1e15 {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Number of repetitions `r` of the steady-state period that follow a one-time startup until the total loss
/// reaches `eol` [%]. `(q_cyc0, q_cal0)` is the state after the startup and `(q_cyc1, q_cal1)` the state after the
/// startup and one steady-state period (the period is stepped from the startup state, so the equivalent-age
/// inversion of [`FadeState::step`] holds). A loss that grows as $q = k\,x^{z}$ in the equivalent throughput / age
/// $x$ grows linearly in $u = q^{1/z}$ per repetition, hence
/// $\left(u_{cyc,0} + r\,\Delta u_{cyc}\right)^{z_{cyc}} + \left(u_{cal,0} + r\,\Delta u_{cal}\right)^{z_{cal}} = eol$.
/// Without startup (`q_*0 = 0`) this is [`repeats_to_eol`]. `None` when the period causes no loss.
pub fn repeats_to_eol_after_startup(
    (q_cyc0, q_cal0): (f64, f64),
    (q_cyc1, q_cal1): (f64, f64),
    eol: f64,
    z_cyc: f64,
    z_cal: f64,
) -> Option<f64> {
    if !(q_cyc1 + q_cal1 - q_cyc0 - q_cal0 > 0.0) || !(eol > 0.0) {
        return None;
    }
    if q_cyc0 + q_cal0 >= eol {
        return Some(0.0);
    }
    let u = |q: f64, z: f64| q.max(0.0).powf(1.0 / z);
    let (uc0, uk0) = (u(q_cyc0, z_cyc), u(q_cal0, z_cal));
    let (duc, duk) = ((u(q_cyc1, z_cyc) - uc0).max(0.0), (u(q_cal1, z_cal) - uk0).max(0.0));
    let f = |r: f64| (uc0 + r * duc).powf(z_cyc) + (uk0 + r * duk).powf(z_cal) - eol;
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    while f(hi) < 0.0 && hi < 1e15 {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

// ------------------------------------------------------------------ NMC / NCA (Schmalstieg 2014), DOD rainflow & Li-plating risk

use crate::life::rainflow;

/// Battery aging chemistry presets.
pub const BATTERY_CHEMISTRIES: &[&str] =
    &["LiFePO4 (Wang 2011 cycle + Schmalstieg calendar)", "NMC / NCA (Schmalstieg 2014 + resistance rise)"];

/// Schmalstieg et al. (2014, *J. Power Sources* 257, 325–334) NMC cycle capacity-loss slope
/// $\beta_{\text{cap}}$ in $Q_{\text{cyc}}[\%] = 100\,\beta_{\text{cap}}\,\sqrt{Q_{\text{Ah}}}$
/// with an Arrhenius temperature scaling anchored at 25 °C ($E_a \approx 0.25\text{ eV}$).
pub fn schmalstieg_beta_cap(v_avg: f64, dod: f64, t_k: f64) -> f64 {
    let dod_c = dod.clamp(0.01, 1.0);
    let base = 7.348e-3 * (v_avg - 3.667).powi(2) + 7.600e-4 + 4.081e-3 * dod_c;
    // Mild Arrhenius factor around 298.15 K (E_a / R ~ 2900 K) for off-reference temperature runs.
    let tfac = (2900.0 * (1.0 / 298.15 - 1.0 / t_k.max(220.0))).exp().clamp(0.25, 6.0);
    (base * tfac).max(0.0)
}

/// Schmalstieg et al. (2014) calendar internal resistance growth factor $\alpha_R$ in
/// $\Delta R_{\text{cal}}[\%] = 100\,\alpha_R\,t_d^{0.75}$.
pub fn schmalstieg_r_cal_alpha(v: f64, t_k: f64) -> f64 {
    ((5.270 * v - 16.32) * 1.0e5 * (-5986.0 / t_k.max(220.0)).exp()).max(0.0)
}

/// Schmalstieg et al. (2014) cycle internal resistance growth slope $\beta_R$ in
/// $\Delta R_{\text{cyc}}[\%] = 100\,\beta_R\,Q_{\text{Ah}}$ (linear in Ah throughput).
pub fn schmalstieg_r_cyc_beta(v_avg: f64, dod: f64, t_k: f64) -> f64 {
    let dod_c = dod.clamp(0.01, 1.0);
    let base = (2.153e-4 * (v_avg - 3.725).powi(2) - 1.521e-5 + 2.798e-4 * dod_c).max(1.0e-5);
    let tfac = (2500.0 * (1.0 / 298.15 - 1.0 / t_k.max(220.0))).exp().clamp(0.3, 5.0);
    base * tfac
}

/// Integrate SOC trajectory from current `i_a` [A] (positive = discharge) and rainflow-count
/// SOC swings to compute cycle-weighted mean depth-of-discharge $\overline{\Delta\text{DOD}} \in (0, 1]$,
/// total SOC cycles, and peak-to-peak SOC excursion.
pub fn rainflow_soc_dod(t: &[f64], i_a: &[f64], cap_ah: f64, soc0: f64) -> (f64, f64, f64) {
    let n = t.len().min(i_a.len());
    if n < 2 || !(cap_ah > 0.0) {
        return (0.2, 0.0, 0.0);
    }
    let mut soc = Vec::with_capacity(n);
    let mut s = soc0.clamp(0.0, 1.0);
    soc.push(s);
    for k in 1..n {
        let dt = (t[k] - t[k - 1]).max(0.0);
        let im = 0.5 * (i_a[k - 1] + i_a[k]);
        s = (s - im * dt / (3600.0 * cap_ah)).clamp(0.0, 1.0);
        soc.push(s);
    }
    let s_min = soc.iter().copied().fold(f64::INFINITY, f64::min);
    let s_max = soc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span_soc = (s_max - s_min).max(0.0);
    let cycles = rainflow::rainflow(&soc, 1e-4);
    let total_c = rainflow::total_count(&cycles);
    let mean_dod = if total_c > 0.0 {
        // Weight DOD swings by count * range^2 (energy-weighted effective DOD) / (count * range)
        let num: f64 = cycles.iter().map(|c| c.count * c.range * c.range).sum();
        let den: f64 = cycles.iter().map(|c| c.count * c.range).sum();
        if den > 0.0 { (num / den).clamp(0.01, 1.0) } else { span_soc.clamp(0.01, 1.0) }
    } else {
        span_soc.clamp(0.01, 1.0)
    };
    (mean_dod, total_c, span_soc)
}

/// Cold fast-charge lithium-plating risk indicator (Petzl & Danzer 2014 / Waldmann et al. 2014):
/// evaluates charging current (`i_a < 0` when discharge is positive, or `|i_a|` if `charge_neg` is false)
/// against an empirical graphite-anode temperature-dependent safe charging C-rate boundary
/// $C_{\text{safe}}(T) = 0.5\,\exp(0.065\,(T_{^\circ\text{C}} - 15))$ below 25 °C (above 25 °C
/// $C_{\text{safe}}$ grows rapidly so plating risk is negligible below ~3C).
///
/// Returns `(peak_risk_index, plating_time_s)` where `risk_index = C_chg / C_safe(T)`
/// (`>= 1.0` indicates Li-plating onset).
pub fn li_plating_risk(t: &[f64], i_a: &[f64], temp_k: &[f64], cap_ah: f64) -> (f64, f64) {
    let n = t.len().min(i_a.len()).min(temp_k.len());
    if n < 2 || !(cap_ah > 0.0) {
        return (0.0, 0.0);
    }
    let risk_at = |i_val: f64, tk: f64| -> f64 {
        // Negative current denotes charging by passive-load / discharge-positive convention.
        if i_val >= 0.0 {
            return 0.0;
        }
        let c_chg = i_val.abs() / cap_ah;
        let t_c = tk - 273.15;
        let c_safe = (0.5 * (0.065 * (t_c - 15.0)).exp()).clamp(0.02, 5.0);
        c_chg / c_safe
    };
    let mut peak = 0.0_f64;
    let mut time_plating = 0.0_f64;
    for k in 1..n {
        let r0 = risk_at(i_a[k - 1], temp_k[k - 1]);
        let r1 = risk_at(i_a[k], temp_k[k]);
        let rm = 0.5 * (r0 + r1);
        peak = peak.max(r0.max(r1));
        if rm >= 1.0 {
            time_plating += (t[k] - t[k - 1]).max(0.0);
        }
    }
    (peak, time_plating)
}

/// NMC / NCA fade state tracking both capacity loss [%] and internal resistance growth $\Delta R_0/R_0$ [%].
#[derive(Clone, Copy, Debug, Default)]
pub struct NmcFadeState {
    pub q_cyc: f64,
    pub q_cal: f64,
    pub r_cyc_pct: f64,
    pub r_cal_pct: f64,
    pub ah_eq: f64,
    pub age_eq_d: f64,
    pub r_age_eq_d: f64,
    pub ah_total: f64,
}

impl NmcFadeState {
    pub fn loss(&self) -> f64 {
        self.q_cyc + self.q_cal
    }
    pub fn resistance_rise_pct(&self) -> f64 {
        self.r_cyc_pct + self.r_cal_pct
    }

    /// Advance NMC fade by `dt` [s] at current `i_a` [A], temperature `t_k` [K], voltage `v` [V],
    /// and effective rainflow depth-of-discharge `dod`.
    pub fn step(&mut self, p: &FadeParams, i_a: f64, t_k: f64, v: f64, dod: f64, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        let dah = i_a.abs() * dt / 3600.0;
        if dah > 0.0 {
            // Schmalstieg 2014 cycle capacity fade: Q_cyc[%] = 100 * beta_cap * sqrt(Ah)
            let k = 100.0 * schmalstieg_beta_cap(v, dod, t_k) * p.cycle_scale;
            if k > 0.0 {
                self.ah_eq = if self.q_cyc > 0.0 { (self.q_cyc / k).powi(2) } else { 0.0 };
                self.ah_eq += dah;
                self.q_cyc = k * self.ah_eq.sqrt();
            }
            // Linear resistance growth with Ah throughput
            self.r_cyc_pct += 100.0 * schmalstieg_r_cyc_beta(v, dod, t_k) * p.cycle_scale * dah;
            self.ah_total += dah;
        }
        if p.calendar {
            let a = calendar_alpha(v, t_k) * p.cal_scale;
            if a > 0.0 {
                self.age_eq_d = if self.q_cal > 0.0 { (self.q_cal / a).powf(1.0 / 0.75) } else { 0.0 };
                self.age_eq_d += dt / 86400.0;
                self.q_cal = a * self.age_eq_d.powf(0.75);
            }
            let ar = 100.0 * schmalstieg_r_cal_alpha(v, t_k) * p.cal_scale;
            if ar > 0.0 {
                self.r_age_eq_d = if self.r_cal_pct > 0.0 { (self.r_cal_pct / ar).powf(1.0 / 0.75) } else { 0.0 };
                self.r_age_eq_d += dt / 86400.0;
                self.r_cal_pct = ar * self.r_age_eq_d.powf(0.75);
            }
        }
    }
}
