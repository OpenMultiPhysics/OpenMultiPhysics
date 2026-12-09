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
