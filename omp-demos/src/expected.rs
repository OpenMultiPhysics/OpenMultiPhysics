//! Machine-checkable expected values of the example library.
//!
//! Many example descriptions state an analytic or published result ("mean current = D V / R",
//! "f = 1 / (2 pi sqrt(L C))", ...). This table turns those statements into data:
//! one [`Expected`] entry names an example, a case, a result channel, a statistic of that channel
//! (final value, extremum, mean over a window, period, ...), the value and a tolerance. The generic
//! test `tests/demos/demo_expected_values.rs` runs every listed example case once and compares.
//!
//! Rules for an entry:
//! - The value is the analytic or published number, derived from the formula named in `source`
//!   (or stated in the example description), never the number a run happened to give.
//! - The tolerance is the one the description states, or one that follows from the discretization
//!   (time step, mesh size, window length) and is explained in a comment next to the entry.
//! - An example whose run does not reproduce its stated value gets no entry; that is a finding.
//!
//! The entries live in one file per topic under `expected/`, each exporting `pub const ENTRIES`;
//! a new topic file is added by one `mod` line and one `extend` line in [`expected`]. An entry
//! is a single line, so topic files that different people extend merge without conflicts.

use omp_core::run::CaseResult;
use std::collections::BTreeMap;

mod acoustics;
mod applications;
mod cfd;
mod combustion;
mod composites;
mod contact;
mod control;
mod electrical_circuits;
mod electrical_drives;
mod engines;
mod fea_beams;
mod fea_shells;
mod fea_solids;
mod gas;
mod heat_transfer;
mod hydraulics;
mod internal_flow;
mod joints;
mod life;
mod magnetics;
mod manufacturing;
mod mechanisms;
mod modal;
mod peridynamics;
mod power_train;
mod refrigeration;
mod robotics;
mod semiconductors;
mod vehicle;

/// Optional part a case needs. The test skips the entry (or fails when the matching
/// `OMP_REQUIRE_*` variable is set) when it is missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// runs everywhere
    None,
    /// Cantera chemistry (`OMP_REQUIRE_CANTERA`)
    Cantera,
    /// `omp-lbm` helper and a compute device (`OMP_REQUIRE_LBM`)
    Lbm,
    /// runs for more than about a minute; skipped when `OMP_SKIP_SLOW` is set
    Slow,
}

/// Statistic of a result channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stat {
    /// last sample
    Final,
    /// largest sample
    Max,
    /// smallest sample
    Min,
    /// largest absolute sample
    MaxAbs,
    /// time average over `[t0, t1]` (trapezoid rule on the samples inside the window)
    Mean(f64, f64),
    /// root mean square over `[t0, t1]`
    Rms(f64, f64),
    /// max - min over `[t0, t1]`
    PeakToPeak(f64, f64),
    /// mean period of the oscillation about its mean, from the crossings after `t0` (needs 3 or more)
    Period(f64),
    /// value at time `t` (linear interpolation between samples)
    At(f64),
    /// mean slope (y(t1) - y(t0)) / (t1 - t0) from the interpolated values: an acceleration or rate
    Slope(f64, f64),
    /// value at time `t` divided by the last sample (field diffusion: B(t) / B_final)
    AtOverFinal(f64),
    /// first time after which the channel rises through `level` (linear interpolation)
    CrossUp(f64),
    /// first time after which the channel falls through `level`
    CrossDown(f64),
    /// result metric `comp:channel` (scalar the study reports, not a time history)
    Metric,
    /// natural frequency [Hz] of mode `k` (0 based); `comp` and `channel` are empty
    ModeFreq(usize),
    /// pointwise sum of `(comp, channel)` channels (or sum of scalar metrics when `inner` is `Stat::Metric`),
    /// reduced by `inner` (`Final`, `Mean`, `Max`, `Min`, `MaxAbs`, `At`, `Metric`, ...);
    /// the entry's `comp` and `channel` serve as a human-readable label
    SumChannels(&'static [(&'static str, &'static str)], &'static Stat),
    /// difference between this entry's case and `other_case`: `inner(self.case) - inner(other_case)`
    CaseDiff(usize, &'static Stat),
    /// ratio of this entry's case to `other_case`: `inner(self.case) / inner(other_case)`
    CaseRatio(usize, &'static Stat),
    /// largest pointwise `|y(self.case, t) - y(other_case, t)|` over the run, curve, or spectrum
    CaseMaxAbsDiff(usize),
    /// ratio of the central finite difference across cases `(lo, hi)` to a derivative channel/metric in `self.case`:
    /// `((inner(hi, comp, obj_channel) - inner(lo, comp, obj_channel)) / delta) / inner(self.case, comp, channel)`
    /// (equals `1.0` when an adjoint or analytic sensitivity matches central finite differences)
    CaseFdOverDeriv { lo: usize, hi: usize, delta: f64, obj_channel: &'static str, inner: &'static Stat },
}

/// Tolerance of a comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tol {
    /// |got - value| <= r |value|
    Rel(f64),
    /// |got - value| <= a
    Abs(f64),
}

/// Kind of series an entry reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Series {
    /// result channel over time
    Channel,
    /// x-y curve of a DC or property sweep
    Curve,
    /// spectrum of a frequency study
    Spectrum,
}

/// One expected value.
#[derive(Clone, Copy, Debug)]
pub struct Expected {
    /// example id (file name)
    pub id: &'static str,
    /// case index of the example (0 when it has none)
    pub case: usize,
    /// component name of the result channel
    pub comp: &'static str,
    /// channel name
    pub channel: &'static str,
    pub stat: Stat,
    /// analytic or published value, in the unit of the channel
    pub value: f64,
    pub tol: Tol,
    /// the formula or reference the value comes from
    pub source: &'static str,
    pub need: Need,
    /// where the series comes from: a time history (channel), an x-y curve (DC sweep, property sweep) or a
    /// frequency spectrum; the statistic runs over x or the frequency in place of the time
    pub series: Series,
}

/// Entry that needs nothing optional (the usual one).
pub const fn ex(
    id: &'static str,
    case: usize,
    comp: &'static str,
    channel: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel, stat, value, tol, source, need: Need::None, series: Series::Channel }
}

/// Entry that needs an optional part or a long run.
pub const fn ex_need(
    need: Need,
    id: &'static str,
    case: usize,
    comp: &'static str,
    channel: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel, stat, value, tol, source, need, series: Series::Channel }
}

/// Entry on an x-y curve (`comp`, curve `name`): `Stat::At(x)`, `Stat::CrossUp(y)`, `Stat::Max`, ... run over x.
pub const fn ex_curve(
    id: &'static str,
    case: usize,
    comp: &'static str,
    name: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel: name, stat, value, tol, source, need: Need::None, series: Series::Curve }
}

/// Entry on an x-y curve (`comp`, curve `name`) that needs an optional part or a long run.
pub const fn ex_curve_need(
    need: Need,
    id: &'static str,
    case: usize,
    comp: &'static str,
    name: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel: name, stat, value, tol, source, need, series: Series::Curve }
}

/// Entry on a frequency spectrum (`comp`, spectrum `name`): `Stat::At(f)`, `Stat::Max`, ... run over the frequency.
pub const fn ex_spec(
    id: &'static str,
    case: usize,
    comp: &'static str,
    name: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel: name, stat, value, tol, source, need: Need::None, series: Series::Spectrum }
}

/// Entry on a frequency spectrum (`comp`, spectrum `name`) that needs an optional part or a long run.
pub const fn ex_spec_need(
    need: Need,
    id: &'static str,
    case: usize,
    comp: &'static str,
    name: &'static str,
    stat: Stat,
    value: f64,
    tol: Tol,
    source: &'static str,
) -> Expected {
    Expected { id, case, comp, channel: name, stat, value, tol, source, need, series: Series::Spectrum }
}

/// Every expected value of the library, topic after topic.
pub fn expected() -> Vec<Expected> {
    let mut v = Vec::new();
    v.extend_from_slice(acoustics::ENTRIES);
    v.extend_from_slice(applications::ENTRIES);
    v.extend_from_slice(cfd::ENTRIES);
    v.extend_from_slice(combustion::ENTRIES);
    v.extend_from_slice(composites::ENTRIES);
    v.extend_from_slice(contact::ENTRIES);
    v.extend_from_slice(control::ENTRIES);
    v.extend_from_slice(electrical_circuits::ENTRIES);
    v.extend_from_slice(electrical_drives::ENTRIES);
    v.extend_from_slice(engines::ENTRIES);
    v.extend_from_slice(fea_beams::ENTRIES);
    v.extend_from_slice(fea_shells::ENTRIES);
    v.extend_from_slice(fea_solids::ENTRIES);
    v.extend_from_slice(gas::ENTRIES);
    v.extend_from_slice(heat_transfer::ENTRIES);
    v.extend_from_slice(hydraulics::ENTRIES);
    v.extend_from_slice(internal_flow::ENTRIES);
    v.extend_from_slice(joints::ENTRIES);
    v.extend_from_slice(life::ENTRIES);
    v.extend_from_slice(magnetics::ENTRIES);
    v.extend_from_slice(manufacturing::ENTRIES);
    v.extend_from_slice(mechanisms::ENTRIES);
    v.extend_from_slice(modal::ENTRIES);
    v.extend_from_slice(peridynamics::ENTRIES);
    v.extend_from_slice(power_train::ENTRIES);
    v.extend_from_slice(refrigeration::ENTRIES);
    v.extend_from_slice(robotics::ENTRIES);
    v.extend_from_slice(semiconductors::ENTRIES);
    v.extend_from_slice(vehicle::ENTRIES);
    v
}

impl Tol {
    /// Whether `got` is within the tolerance of `value`.
    pub fn accepts(self, got: f64, value: f64) -> bool {
        got.is_finite()
            && match self {
                Tol::Rel(r) => (got - value).abs() <= r * value.abs(),
                Tol::Abs(a) => (got - value).abs() <= a,
            }
    }
}

fn lookup_series<'a>(
    r: &'a CaseResult,
    series: Series,
    comp: &str,
    channel: &str,
) -> Result<(&'a [f64], &'a [f64]), String> {
    match series {
        Series::Spectrum => {
            let sp = r.spectra.iter().find(|c| c.comp == comp && c.name == channel).ok_or_else(|| {
                let names: Vec<&str> = r.spectra.iter().filter(|c| c.comp == comp).map(|c| c.name.as_str()).collect();
                format!("spectrum {comp}:{channel} missing (spectra of {comp}: {names:?})")
            })?;
            Ok((&sp.freq, &sp.data))
        }
        Series::Curve => {
            let c = r.curves.iter().find(|c| c.comp == comp && c.name == channel).ok_or_else(|| {
                let names: Vec<&str> = r.curves.iter().filter(|c| c.comp == comp).map(|c| c.name.as_str()).collect();
                format!("curve {comp}:{channel} missing (curves of {comp}: {names:?})")
            })?;
            Ok((&c.x, &c.y))
        }
        Series::Channel => {
            let k = r.channels.iter().position(|c| c.comp == comp && c.name == channel).ok_or_else(|| {
                let names: Vec<&str> = r.channels.iter().filter(|c| c.comp == comp).map(|c| c.name.as_str()).collect();
                if names.is_empty() {
                    format!("no channel of component '{comp}'")
                } else {
                    format!("channel {comp}:{channel} missing (channels of {comp}: {names:?})")
                }
            })?;
            Ok((&r.time, &r.data[k]))
        }
    }
}

fn lookup_metric(r: &CaseResult, comp: &str, channel: &str) -> Result<f64, String> {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == channel).map(|m| m.2).ok_or_else(|| {
        let names: Vec<String> = r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.clone()).collect();
        format!("metric {comp}:{channel} missing (metrics of {comp}: {names:?})")
    })
}

fn collect_stat_cases(stat: Stat, out: &mut Vec<usize>) {
    match stat {
        Stat::CaseDiff(other, inner) | Stat::CaseRatio(other, inner) => {
            if !out.contains(&other) {
                out.push(other);
            }
            collect_stat_cases(*inner, out);
        }
        Stat::CaseMaxAbsDiff(other) => {
            if !out.contains(&other) {
                out.push(other);
            }
        }
        Stat::CaseFdOverDeriv { lo, hi, inner, .. } => {
            if !out.contains(&lo) {
                out.push(lo);
            }
            if !out.contains(&hi) {
                out.push(hi);
            }
            collect_stat_cases(*inner, out);
        }
        _ => {}
    }
}

impl Expected {
    /// All case indices that must be run to evaluate this entry (always includes `self.case`).
    pub fn referenced_cases(&self) -> Vec<usize> {
        let mut out = vec![self.case];
        collect_stat_cases(self.stat, &mut out);
        out
    }

    /// Evaluate a single-case or cross-case entry against the map of run results for this example.
    pub fn evaluate_cases(&self, cases: &BTreeMap<usize, CaseResult>) -> Result<f64, String> {
        match self.stat {
            Stat::CaseDiff(other, inner) => {
                let a = Expected { stat: *inner, ..*self }.evaluate_cases(cases)?;
                let b = Expected { case: other, stat: *inner, ..*self }.evaluate_cases(cases)?;
                Ok(a - b)
            }
            Stat::CaseRatio(other, inner) => {
                let a = Expected { stat: *inner, ..*self }.evaluate_cases(cases)?;
                let b = Expected { case: other, stat: *inner, ..*self }.evaluate_cases(cases)?;
                if b == 0.0 {
                    return Err(format!("case {other} denominator value is zero"));
                }
                Ok(a / b)
            }
            Stat::CaseMaxAbsDiff(other) => {
                let ra = cases.get(&self.case).ok_or_else(|| format!("case {} result missing", self.case))?;
                let rb = cases.get(&other).ok_or_else(|| format!("case {other} result missing"))?;
                let (ta, ya) = lookup_series(ra, self.series, self.comp, self.channel)?;
                let (tb, yb) = lookup_series(rb, self.series, self.comp, self.channel)?;
                let na = ta.len().min(ya.len());
                let nb = tb.len().min(yb.len());
                if na == 0 || nb == 0 {
                    return Err("empty result".into());
                }
                if !ya[..na].iter().chain(&yb[..nb]).chain(&ta[..na]).chain(&tb[..nb]).all(|v| v.is_finite()) {
                    return Err(format!("non-finite sample in case {} or case {other}", self.case));
                }
                let eps = 1e-9 * ta[na - 1].abs().max(1.0);
                if na == nb && (0..na).all(|i| (ta[i] - tb[i]).abs() <= eps) {
                    Ok((0..na).fold(0.0_f64, |m, i| m.max((ya[i] - yb[i]).abs())))
                } else {
                    let mut m = 0.0_f64;
                    for i in 0..na {
                        let y_other = Stat::At(ta[i]).of(&tb[..nb], &yb[..nb])?;
                        m = m.max((ya[i] - y_other).abs());
                    }
                    Ok(m)
                }
            }
            Stat::CaseFdOverDeriv { lo, hi, delta, obj_channel, inner } => {
                if delta == 0.0 {
                    return Err("finite-difference step delta is zero".into());
                }
                let v_lo = Expected { case: lo, channel: obj_channel, stat: *inner, ..*self }.evaluate_cases(cases)?;
                let v_hi = Expected { case: hi, channel: obj_channel, stat: *inner, ..*self }.evaluate_cases(cases)?;
                let v_deriv = Expected { stat: *inner, ..*self }.evaluate_cases(cases)?;
                if v_deriv == 0.0 {
                    return Err("derivative value is zero".into());
                }
                Ok(((v_hi - v_lo) / delta) / v_deriv)
            }
            _ => {
                let r = cases.get(&self.case).ok_or_else(|| format!("case {} result missing", self.case))?;
                self.evaluate(r)
            }
        }
    }

    /// Statistic of the result of the case this entry names.
    ///
    /// Errors name what is missing (channel, comp, too few oscillations), so the test can list it.
    pub fn evaluate(&self, r: &CaseResult) -> Result<f64, String> {
        match self.stat {
            Stat::ModeFreq(k) => {
                return r
                    .modes
                    .get(k)
                    .map(|m| m.freq)
                    .ok_or_else(|| format!("mode {k} missing ({} modes)", r.modes.len()));
            }
            Stat::SumChannels(list, inner) => {
                if list.is_empty() {
                    return Err("SumChannels list is empty".into());
                }
                if *inner == Stat::Metric {
                    let mut sum = 0.0;
                    for &(comp, ch) in list {
                        sum += lookup_metric(r, comp, ch)?;
                    }
                    return Ok(sum);
                }
                let mut pairs = Vec::with_capacity(list.len());
                for &(comp, ch) in list {
                    pairs.push(lookup_series(r, self.series, comp, ch)?);
                }
                let (t0, _) = pairs[0];
                let n = pairs.iter().map(|(t, y)| t.len().min(y.len())).min().unwrap_or(0);
                if n == 0 {
                    return Err("empty result".into());
                }
                let mut sum = vec![0.0_f64; n];
                for &(_, y) in &pairs {
                    for i in 0..n {
                        sum[i] += y[i];
                    }
                }
                return inner.of(&t0[..n], &sum);
            }
            Stat::CaseDiff(..) | Stat::CaseRatio(..) | Stat::CaseMaxAbsDiff(..) | Stat::CaseFdOverDeriv { .. } => {
                return Err("cross-case statistic requires evaluate_cases".into());
            }
            Stat::Metric => {
                return lookup_metric(r, self.comp, self.channel);
            }
            _ => {}
        }
        let (x, y) = lookup_series(r, self.series, self.comp, self.channel)?;
        self.stat.of(x, y)
    }
}

impl Stat {
    /// The statistic of the samples `y` taken at times `t`.
    pub fn of(self, t: &[f64], y: &[f64]) -> Result<f64, String> {
        let n = t.len().min(y.len());
        if n == 0 {
            return Err("empty result".into());
        }
        let (t, y) = (&t[..n], &y[..n]);
        // `f64::max` / `f64::min` return the other operand for a NaN, so an extremum of a diverged run would read
        // as 0: a non-finite sample is an error for every statistic
        if let Some(i) = (0..n).find(|&i| !t[i].is_finite() || !y[i].is_finite()) {
            return Err(format!("non-finite sample at index {i} (t = {}, y = {})", t[i], y[i]));
        }
        let window = |t0: f64, t1: f64| -> Result<(Vec<f64>, Vec<f64>), String> {
            let idx: Vec<usize> = (0..n)
                .filter(|&i| {
                    t[i] >= t0 - 1e-12 * t[n - 1].abs().max(1.0) && t[i] <= t1 + 1e-12 * t[n - 1].abs().max(1.0)
                })
                .collect();
            if idx.len() < 2 {
                return Err(format!(
                    "window [{t0}, {t1}] holds {} samples (run covers [{}, {}])",
                    idx.len(),
                    t[0],
                    t[n - 1]
                ));
            }
            Ok((idx.iter().map(|&i| t[i]).collect(), idx.iter().map(|&i| y[i]).collect()))
        };
        let trapz = |tw: &[f64], yw: &[f64]| -> f64 {
            tw.windows(2).zip(yw.windows(2)).map(|(a, b)| 0.5 * (b[0] + b[1]) * (a[1] - a[0])).sum::<f64>()
        };
        Ok(match self {
            Stat::Final => y[n - 1],
            Stat::Max => y.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            Stat::Min => y.iter().cloned().fold(f64::INFINITY, f64::min),
            Stat::MaxAbs => y.iter().fold(0.0, |m, v| m.max(v.abs())),
            Stat::Mean(t0, t1) => {
                let (tw, yw) = window(t0, t1)?;
                trapz(&tw, &yw) / (tw[tw.len() - 1] - tw[0])
            }
            Stat::Rms(t0, t1) => {
                let (tw, yw) = window(t0, t1)?;
                let y2: Vec<f64> = yw.iter().map(|v| v * v).collect();
                (trapz(&tw, &y2) / (tw[tw.len() - 1] - tw[0])).sqrt()
            }
            Stat::PeakToPeak(t0, t1) => {
                let (_, yw) = window(t0, t1)?;
                yw.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - yw.iter().cloned().fold(f64::INFINITY, f64::min)
            }
            Stat::Period(t0) => {
                let pts: Vec<(f64, f64)> = (0..n).filter(|&i| t[i] > t0).map(|i| (t[i], y[i])).collect();
                if pts.len() < 2 {
                    return Err(format!("no samples after t0 = {t0}"));
                }
                let mean = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
                let cross: Vec<f64> = pts
                    .windows(2)
                    .filter(|w| (w[0].1 - mean) * (w[1].1 - mean) < 0.0)
                    .map(|w| w[0].0 + (w[1].0 - w[0].0) * (mean - w[0].1) / (w[1].1 - w[0].1))
                    .collect();
                if cross.len() < 3 {
                    return Err(format!("only {} crossings of the mean after t0 = {t0}", cross.len()));
                }
                2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64
            }
            Stat::At(tq) => {
                if n < 2 {
                    return Err("fewer than 2 samples".into());
                }
                let eps = 1e-9 * t[n - 1].abs().max(1.0);
                if tq < t[0] - eps || tq > t[n - 1] + eps {
                    return Err(format!("t = {tq} outside the run [{}, {}]", t[0], t[n - 1]));
                }
                let j = (0..n - 1).find(|&i| t[i + 1] >= tq).unwrap_or(n - 2);
                let w = if t[j + 1] > t[j] { (tq - t[j]) / (t[j + 1] - t[j]) } else { 0.0 };
                y[j] + w * (y[j + 1] - y[j])
            }
            Stat::Slope(t0, t1) => {
                if t1 <= t0 {
                    return Err("slope window is empty".into());
                }
                (Stat::At(t1).of(t, y)? - Stat::At(t0).of(t, y)?) / (t1 - t0)
            }
            Stat::AtOverFinal(tq) => {
                let v = Stat::At(tq).of(t, y)?;
                if y[n - 1] == 0.0 {
                    return Err("final value is zero".into());
                }
                v / y[n - 1]
            }
            Stat::CrossUp(level) | Stat::CrossDown(level) => {
                let up = matches!(self, Stat::CrossUp(_));
                let hit = (0..n - 1)
                    .find(|&i| if up { y[i] < level && y[i + 1] >= level } else { y[i] > level && y[i + 1] <= level });
                match hit {
                    Some(i) => t[i] + (t[i + 1] - t[i]) * (level - y[i]) / (y[i + 1] - y[i]),
                    None => {
                        return Err(format!(
                            "channel never crosses {level} {}",
                            if up { "upward" } else { "downward" }
                        ));
                    }
                }
            }
            Stat::Metric
            | Stat::ModeFreq(_)
            | Stat::SumChannels(..)
            | Stat::CaseDiff(..)
            | Stat::CaseRatio(..)
            | Stat::CaseMaxAbsDiff(..)
            | Stat::CaseFdOverDeriv { .. } => unreachable!("handled in Expected::evaluate / evaluate_cases"),
        })
    }
}
