//! Rolling bearing life: basic rating life $L_{10}$ (Lundberg and Palmgren 1947; the formula standardized as the
//! ISO 281 basic rating life), equivalent load of a varying load / speed history, and the modified life
//! $L_{nm} = a_1 a_{life} L_{10}$ with a Weibull reliability factor and a user-given life-modification factor.
//!
//! # Equations
//! * Basic rating life [million revolutions]: $L_{10} = (C/P)^p$ with $p = 3$ (ball) or $10/3$ (roller)
//!   and the dynamic equivalent load $P = X F_r + Y F_a$ [N]; in hours at the speed $n$ [rpm]:
//!   $L_{10h} = 10^6 L_{10} / (60 n)$.
//! * Varying load $P(t)$ and speed $n(t)$: $P_m = \left(\int n P^p dt / \int n\, dt\right)^{1/p}$, mean speed
//!   $n_m = \int n\, dt / T$ (time fractions as weights; Palmgren-Miner).
//! * Reliability factor from the two-parameter Weibull life distribution (Weibull 1951; Harris and Kotzalas,
//!   *Rolling Bearing Analysis*, 5th ed., ch. 11): survival $S = \exp[-(L/\theta)^e]$ gives for the life at the
//!   reliability $R$ relative to the life at 90 %: $a_1 = [\ln(1/R) / \ln(1/0.9)]^{1/e}$, with the Weibull slope
//!   $e = 1.5$ by default (Lundberg-Palmgren: $10/9$ for ball and $9/8$ for roller bearings in the original theory;
//!   larger slopes are the practice for modern clean steels). The user may also give $a_1$ directly.
//! * The life-modification factor $a_{life}$ (fatigue limit, lubrication film, contamination) is an input: take it from
//!   the bearing maker's rating method or from your own data (1 = no modification). The fatigue-limit idea behind
//!   such factors is that of Ioannides and Harris (1985, *J. Tribology* 107(3), 367-377), but no built-in fit is shipped
//!   because the published factors rest on proprietary calibration.
//!
//! Detailed rating lives with the internal geometry, clearance and tilting moments need a bearing analysis: the
//! equivalent load must then come from such an analysis.

/// Bearing family.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum BearingKind {
    Ball,
    Roller,
}

impl BearingKind {
    /// Life exponent p (3 for ball, 10/3 for roller bearings).
    pub fn p(self) -> f64 {
        match self {
            BearingKind::Ball => 3.0,
            BearingKind::Roller => 10.0 / 3.0,
        }
    }
}

/// Basic rating life L10 [million revolutions] for dynamic load rating `c` and equivalent load `p_load` [N].
pub fn l10_mrev(c: f64, p_load: f64, kind: BearingKind) -> f64 {
    (c / p_load).powf(kind.p())
}

/// Life in hours of `l_mrev` million revolutions at `n_rpm`.
pub fn mrev_to_hours(l_mrev: f64, n_rpm: f64) -> f64 {
    l_mrev * 1.0e6 / (60.0 * n_rpm)
}

/// Dynamic equivalent load $X F_r + Y F_a$ [N].
pub fn equivalent_load(fr: f64, fa: f64, x: f64, y: f64) -> f64 {
    x * fr.abs() + y * fa.abs()
}

/// Equivalent load $P_m$ [N], mean speed $n_m$ [rpm] and revolutions [-] of a load / speed history
/// (`load` [N], `rpm` [rpm] at the times `t` [s], trapezoid rule; the absolute values count).
/// Also returns the cumulative weighted revolutions $\int n P^p dt / 60$ [N^p] at every sample.
pub fn varying_load(t: &[f64], load: &[f64], rpm: &[f64], kind: BearingKind) -> (f64, f64, f64, Vec<f64>) {
    let p = kind.p();
    let n = t.len().min(load.len()).min(rpm.len());
    let mut cum = vec![0.0; n];
    let (mut revs, mut weighted) = (0.0, 0.0);
    for i in 1..n {
        let dt = t[i] - t[i - 1];
        let (n0, n1) = (rpm[i - 1].abs(), rpm[i].abs());
        let (a0, a1) = (n0 * load[i - 1].abs().powf(p), n1 * load[i].abs().powf(p));
        revs += 0.5 * (n0 + n1) * dt / 60.0;
        weighted += 0.5 * (a0 + a1) * dt / 60.0;
        cum[i] = weighted;
    }
    let span = if n > 1 { t[n - 1] - t[0] } else { 0.0 };
    if revs <= 0.0 || span <= 0.0 {
        return (0.0, 0.0, 0.0, cum);
    }
    ((weighted / revs).powf(1.0 / p), revs * 60.0 / span, revs, cum)
}

/// Weibull reliability life factor a1 for the reliability `reliability` in percent (50 ... 99.99) and the Weibull
/// slope `slope`: $a_1 = [\ln(1/R)/\ln(1/0.9)]^{1/e}$, the life at the reliability R relative to the L10 life (90 %).
pub fn a1_weibull(reliability: f64, slope: f64) -> f64 {
    let r = (reliability / 100.0).clamp(0.5, 0.9999);
    let e = slope.max(0.1);
    ((1.0 / r).ln() / (1.0 / 0.9f64).ln()).powf(1.0 / e)
}

/// Weibull slope of the default reliability factor.
pub const WEIBULL_SLOPE: f64 = 1.5;

/// Reliability life factor a1 for the reliability in percent with the default Weibull slope of 1.5.
pub fn a1_reliability(reliability: f64) -> f64 {
    a1_weibull(reliability, WEIBULL_SLOPE)
}
