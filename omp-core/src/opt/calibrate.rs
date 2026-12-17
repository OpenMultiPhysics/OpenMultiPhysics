//! Guided calibration bench: fits model parameters to measured data.
//!
//! # Workflow
//!
//! 1. Read the measurement with [`crate::daq`] (NI TDMS, ASAM MDF4, HDF5, oscilloscope CSV) or build a
//!    [`DaqFile`] in memory.
//! 2. Describe the problem in a [`CalSetup`]: the **parameters** to fit (case parameters of the model, with
//!    bounds, optional log scale and initial guess), the **channel map** measured channel ↔ model result channel
//!    (`Component.channel`, optional gain / offset to convert units, weight and normalization scale) and the
//!    optimizer.
//! 3. Run [`calibrate_project`] (the model is simulated through [`crate::run::run_eval_single`] for every
//!    candidate) or [`calibrate`] with any model closure returning a [`ModelTrace`].
//! 4. Apply the result: [`CalResult::apply_to_project`] writes the fitted values into the case parameters,
//!    [`export_luts`] turns fitted table values into E1 [`TableAsset`] lookup tables
//!    ([`CalSetup::luts`], parameters named `table[i]`, `table[i][j]`, `table[i][j][k]`).
//!
//! # Objective
//!
//! With measured samples `y_{k,i}` at times `t_{k,i}`, the model trace `m_k(t)` (linear interpolation) and the
//! channel map `ŷ = gain·m + offset`, the residuals are
//!
//! ```text
//! r_{k,i} = sqrt(w_k / (W·N_k)) · (ŷ_k(t_{k,i} − τ) − y_{k,i}) / s_k ,   W = Σ w_k
//! ```
//!
//! and the cost is `Σ r² = Σ_k (w_k / W)·NRMSE_k²`, the weighted mean of the squared normalized RMS errors
//! `NRMSE_k = RMSE_k / s_k` (`s_k` = the channel `scale`, default the measured peak-to-peak range). The optional
//! time offset `τ` ([`CalSetup::max_time_shift`]) is fitted as an extra parameter, seeded by a cross-correlation
//! lag scan ([`estimate_lag`]); it makes the objective time-aligned.
//!
//! # Optimizers (all from this crate)
//!
//! * [`CalMethod::NelderMead`] — [`crate::opt::local::nelder_mead_box`] on the unit cube,
//! * [`CalMethod::LbfgsB`] — [`crate::opt::lbfgsb::minimize_box`] with the Gauss–Newton gradient `2 Jᵀr` from a
//!   finite-difference Jacobian of the residuals,
//! * [`CalMethod::BayesOpt`] — [`crate::opt::optimize_fn`] with the Bayesian-optimization engine,
//! * [`CalMethod::Adjoint`] — for projects only: the misfit is written as a `KPI` expression
//!   (`at_time(...)` samples) and given to [`crate::opt::engine::run_optimization_with_setup`], which uses the exact
//!   discrete adjoint gradients of `adjoint_dispatch` when the model is eligible; it falls back to the
//!   finite-difference L-BFGS-B path (and says so in the log) when the engine cannot evaluate the expression,
//! * [`CalMethod::LevenbergMarquardt`] — damped Gauss–Newton in the unit cube,
//! * [`CalMethod::Auto`] — Nelder–Mead for a coarse start (about a third of the budget), then L-BFGS-B.
//!
//! # Confidence intervals
//!
//! At the optimum the Jacobian `J = ∂r/∂θ` (central differences) gives the covariance
//! `Cov(θ) = s²·(JᵀJ)⁻¹`, `s² = Σr² / (n − p)`, the standard errors `σ_i = sqrt(Cov_ii)` and the two-sided 95 %
//! intervals `θ_i ± t_{0.975, n−p}·σ_i`. The residual scaling cancels in `Cov`, so the intervals assume equal
//! noise in normalized units; they describe the local (linearized) uncertainty and are marked `at_bound` when the
//! optimum sits on a parameter bound.

use crate::daq::{DaqFile, resample_linear};
use crate::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use crate::model::{CaseParam, Project};
use crate::opt::lbfgsb::{LbfgsbConfig, minimize_box};
use crate::opt::local::nelder_mead_box;
use crate::opt::schema::{DesignVar, GradMode, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};
use crate::run::{EvalMode, EvalOptions, EvalRequest};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const BIG: f64 = 1e12;

fn one() -> f64 {
    1.0
}
fn default_evals() -> usize {
    400
}
fn default_samples() -> usize {
    400
}
fn default_seed() -> u64 {
    1
}

/// A model parameter to fit (a case parameter of the project).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalParam {
    pub name: String,
    pub lo: f64,
    pub hi: f64,
    #[serde(default)]
    pub initial: Option<f64>,
    #[serde(default)]
    pub log_scale: bool,
    #[serde(default)]
    pub unit: String,
}

impl CalParam {
    pub fn new(name: &str, lo: f64, hi: f64) -> CalParam {
        CalParam { name: name.into(), lo, hi, initial: None, log_scale: false, unit: String::new() }
    }
    pub fn with_initial(mut self, v: f64) -> CalParam {
        self.initial = Some(v);
        self
    }
    pub fn log(mut self) -> CalParam {
        self.log_scale = true;
        self
    }
}

/// One measured channel mapped to one model result channel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalChannel {
    /// Channel of the measurement file (`group/channel` or a unique channel name).
    pub measured: String,
    /// Model result channel (`Component.channel`); only the position in [`ModelTrace::channels`] matters for closure models.
    pub model: String,
    #[serde(default = "one")]
    pub weight: f64,
    /// Normalization of the error (measured units); default: the peak-to-peak range of the measured samples.
    #[serde(default)]
    pub scale: Option<f64>,
    /// Unit conversion `ŷ = gain·model + offset` from model units to measurement units.
    #[serde(default = "one")]
    pub gain: f64,
    #[serde(default)]
    pub offset: f64,
}

impl CalChannel {
    pub fn new(measured: &str, model: &str) -> CalChannel {
        CalChannel { measured: measured.into(), model: model.into(), weight: 1.0, scale: None, gain: 1.0, offset: 0.0 }
    }
}

/// Optimizer of the calibration (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CalMethod {
    #[default]
    Auto,
    LbfgsB,
    NelderMead,
    BayesOpt,
    Adjoint,
    LevenbergMarquardt,
}

impl CalMethod {
    /// Parses a method name (`auto`, `lbfgsb`, `neldermead`, `bo`, `adjoint`, `lm`; case, `-` and `_` ignored).
    pub fn parse(s: &str) -> Option<CalMethod> {
        Some(match s.trim().to_lowercase().replace(['-', '_', ' '], "").as_str() {
            "auto" | "" => CalMethod::Auto,
            "lbfgsb" | "lbfgs" => CalMethod::LbfgsB,
            "neldermead" | "nm" | "simplex" => CalMethod::NelderMead,
            "bo" | "bayesopt" | "bayesian" => CalMethod::BayesOpt,
            "adjoint" => CalMethod::Adjoint,
            "lm" | "levenbergmarquardt" | "gaussnewton" => CalMethod::LevenbergMarquardt,
            _ => return None,
        })
    }
}

/// Lookup table assembled from fitted parameters named `name[i]` (1-D), `name[i][j]` (2-D) or `name[i][j][k]` (3-D).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalLut {
    pub name: String,
    pub axes: Vec<TableAxis>,
    #[serde(default)]
    pub value_unit: String,
    #[serde(default)]
    pub interp: TableInterp,
    #[serde(default)]
    pub extrap: TableExtrap,
}

/// Complete description of a calibration problem.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalSetup {
    pub params: Vec<CalParam>,
    pub channels: Vec<CalChannel>,
    #[serde(default)]
    pub method: CalMethod,
    /// Budget of model evaluations (finite-difference Jacobian columns count as evaluations).
    #[serde(default = "default_evals")]
    pub max_evals: usize,
    /// Measured time window [s] after `time_origin` is subtracted (default: all samples).
    #[serde(default)]
    pub t_start: Option<f64>,
    #[serde(default)]
    pub t_end: Option<f64>,
    /// Subtracted from the measured times (trigger / recording offset) [s].
    #[serde(default)]
    pub time_origin: f64,
    /// Fit a time offset of the measurement against the model within ± this value [s] (time-aligned objective).
    #[serde(default)]
    pub max_time_shift: Option<f64>,
    /// Residual samples per channel (uniform decimation of longer records).
    #[serde(default = "default_samples")]
    pub max_samples: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub luts: Vec<CalLut>,
}

impl Default for CalSetup {
    fn default() -> Self {
        CalSetup {
            params: Vec::new(),
            channels: Vec::new(),
            method: CalMethod::Auto,
            max_evals: default_evals(),
            t_start: None,
            t_end: None,
            time_origin: 0.0,
            max_time_shift: None,
            max_samples: default_samples(),
            seed: default_seed(),
            luts: Vec::new(),
        }
    }
}

/// Model response on its own time grid: one vector per entry of [`CalSetup::channels`].
#[derive(Clone, Debug, Default)]
pub struct ModelTrace {
    pub time: Vec<f64>,
    pub channels: Vec<Vec<f64>>,
}

/// Fitted value of one parameter with its uncertainty.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalParamFit {
    pub name: String,
    pub unit: String,
    pub initial: f64,
    pub value: f64,
    pub std_err: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub at_bound: bool,
}

/// Goodness of fit of one channel at the optimum.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelFit {
    pub measured: String,
    pub model: String,
    pub n: usize,
    pub rmse: f64,
    pub nrmse: f64,
    pub bias: f64,
    pub max_abs_err: f64,
    pub r2: f64,
}

/// Result of a calibration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalResult {
    pub params: Vec<CalParamFit>,
    /// Fitted time offset [s] (measured against model) when requested.
    pub time_offset: Option<CalParamFit>,
    pub channels: Vec<ChannelFit>,
    /// `Σ r²`, the weighted mean of the squared NRMSE.
    pub cost: f64,
    /// `sqrt(cost)`
    pub nrmse_total: f64,
    pub n_samples: usize,
    pub dof: i64,
    /// Parameter covariance (physical units; model parameters then the time offset); empty if singular.
    pub covariance: Vec<Vec<f64>>,
    pub correlation: Vec<Vec<f64>>,
    pub evals: usize,
    pub method_used: String,
    pub log: Vec<String>,
}

impl CalResult {
    /// Fitted values in the order of [`CalSetup::params`].
    pub fn values(&self) -> Vec<f64> {
        self.params.iter().map(|p| p.value).collect()
    }

    /// Writes the fitted values into the case parameters of `project` (all cases; missing parameters are added).
    pub fn apply_to_project(&self, project: &mut Project) {
        for fit in &self.params {
            if let Some(cp) = project.cases.params.iter_mut().find(|c| c.name == fit.name) {
                let n = cp.values.len().max(1);
                cp.values = vec![fit.value; n];
            } else {
                let n = project.cases.cases.len().max(1);
                project.cases.params.push(CaseParam {
                    name: fit.name.clone(),
                    unit: fit.unit.clone(),
                    description: "calibrated".into(),
                    values: vec![fit.value; n],
                });
            }
        }
    }

    /// Plain-text summary (parameters with confidence intervals, channel fit quality).
    pub fn summary(&self) -> String {
        let mut s = format!(
            "calibration ({}) — {} model evaluations, NRMSE {:.4e}, {} samples, {} dof\n",
            self.method_used, self.evals, self.nrmse_total, self.n_samples, self.dof
        );
        for p in self.params.iter().chain(self.time_offset.iter()) {
            s.push_str(&format!(
                "  {} = {:.6e} {} (95 % CI {:.4e} .. {:.4e}, initial {:.4e}){}\n",
                p.name,
                p.value,
                p.unit,
                p.ci_lo,
                p.ci_hi,
                p.initial,
                if p.at_bound { "  [at bound]" } else { "" }
            ));
        }
        for c in &self.channels {
            s.push_str(&format!(
                "  {} <- {}: RMSE {:.4e}, NRMSE {:.4e}, R2 {:.5}, max |err| {:.4e}\n",
                c.model, c.measured, c.rmse, c.nrmse, c.r2, c.max_abs_err
            ));
        }
        for l in &self.log {
            s.push_str(&format!("  note: {l}\n"));
        }
        s
    }
}

// --------------------------------------------------------------------------------------------- problem

#[derive(Clone, Debug)]
struct Series {
    t: Vec<f64>,
    y: Vec<f64>,
    factor: f64,
    scale: f64,
    gain: f64,
    offset: f64,
}

/// Measured samples prepared for the objective.
pub struct Problem {
    series: Vec<Series>,
    params: Vec<CalParam>,
    names: Vec<(String, String)>,
    shift: Option<f64>,
    n_res: usize,
}

fn validate_setup(setup: &CalSetup) -> Result<(), String> {
    if setup.params.is_empty() {
        return Err("the calibration needs at least one parameter".into());
    }
    if setup.channels.is_empty() {
        return Err("the calibration needs at least one measured / model channel pair".into());
    }
    for p in &setup.params {
        if !(p.lo.is_finite() && p.hi.is_finite() && p.lo < p.hi) {
            return Err(format!(
                "parameter '{}': bounds must be finite with lo < hi (got {} .. {})",
                p.name, p.lo, p.hi
            ));
        }
        if p.log_scale && p.lo <= 0.0 {
            return Err(format!("parameter '{}': a log scale needs lo > 0", p.name));
        }
        if let Some(v) = p.initial
            && (v < p.lo || v > p.hi)
        {
            return Err(format!("parameter '{}': the initial value {v} lies outside [{}, {}]", p.name, p.lo, p.hi));
        }
    }
    for c in &setup.channels {
        if !(c.weight > 0.0 && c.weight.is_finite()) {
            return Err(format!("channel '{}': the weight must be positive", c.measured));
        }
    }
    if let Some(s) = setup.max_time_shift
        && !(s > 0.0 && s.is_finite())
    {
        return Err("max_time_shift must be positive".into());
    }
    Ok(())
}

/// Selects the measured samples of `setup.channels` from `data` and normalizes the residuals.
pub fn build_problem(setup: &CalSetup, data: &DaqFile) -> Result<Problem, String> {
    validate_setup(setup)?;
    let wsum: f64 = setup.channels.iter().map(|c| c.weight).sum();
    let mut series = Vec::new();
    let mut names = Vec::new();
    let mut n_res = 0usize;
    for ch in &setup.channels {
        let meas = data.find(&ch.measured).ok_or_else(|| {
            format!("measured channel '{}' not found; available: {}", ch.measured, data.channel_names().join(", "))
        })?;
        let times = meas.times();
        let lo = setup.t_start.unwrap_or(f64::NEG_INFINITY);
        let hi = setup.t_end.unwrap_or(f64::INFINITY);
        let mut t = Vec::new();
        let mut y = Vec::new();
        for (ti, yi) in times.iter().zip(meas.values.iter()) {
            let tt = ti - setup.time_origin;
            if tt >= lo && tt <= hi && yi.is_finite() && tt.is_finite() {
                t.push(tt);
                y.push(*yi);
            }
        }
        if t.len() < 3 {
            return Err(format!(
                "measured channel '{}' has fewer than 3 finite samples in the fit window",
                ch.measured
            ));
        }
        let max_s = setup.max_samples.max(8);
        if t.len() > max_s {
            let n = t.len();
            let idx: Vec<usize> = (0..max_s).map(|k| (k * (n - 1)) / (max_s - 1)).collect();
            t = idx.iter().map(|&i| t[i]).collect();
            y = idx.iter().map(|&i| y[i]).collect();
        }
        let (ymin, ymax) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &v| (a.0.min(v), a.1.max(v)));
        let mut scale = ch.scale.unwrap_or(ymax - ymin);
        if !(scale.abs() > 1e-300) {
            scale = ymax.abs().max(ymin.abs()).max(1.0);
        }
        let scale = scale.abs();
        let n = t.len();
        n_res += n;
        series.push(Series {
            t,
            y,
            factor: (ch.weight / (wsum * n as f64)).sqrt() / scale,
            scale,
            gain: ch.gain,
            offset: ch.offset,
        });
        names.push((ch.measured.clone(), ch.model.clone()));
    }
    Ok(Problem { series, params: setup.params.clone(), names, shift: setup.max_time_shift, n_res })
}

impl Problem {
    fn n_params(&self) -> usize {
        self.params.len() + usize::from(self.shift.is_some())
    }

    /// Physical value of coordinate `k` at unit coordinate `u`.
    fn phys(&self, k: usize, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        if k < self.params.len() {
            let p = &self.params[k];
            if p.log_scale { p.lo * (p.hi / p.lo).powf(u) } else { p.lo + u * (p.hi - p.lo) }
        } else {
            let m = self.shift.unwrap_or(0.0);
            -m + 2.0 * m * u
        }
    }

    fn unit_of(&self, k: usize, v: f64) -> f64 {
        if k < self.params.len() {
            let p = &self.params[k];
            let u =
                if p.log_scale { (v / p.lo).max(1e-300).ln() / (p.hi / p.lo).ln() } else { (v - p.lo) / (p.hi - p.lo) };
            u.clamp(0.0, 1.0)
        } else {
            let m = self.shift.unwrap_or(1.0);
            ((v + m) / (2.0 * m)).clamp(0.0, 1.0)
        }
    }

    /// `dphys/du` at `u`.
    fn dp_du(&self, k: usize, u: f64) -> f64 {
        if k < self.params.len() {
            let p = &self.params[k];
            if p.log_scale { self.phys(k, u) * (p.hi / p.lo).ln() } else { p.hi - p.lo }
        } else {
            2.0 * self.shift.unwrap_or(0.0)
        }
    }

    fn residuals(&self, trace: &ModelTrace, shift: f64) -> Vec<f64> {
        let mut r = Vec::with_capacity(self.n_res);
        for (k, s) in self.series.iter().enumerate() {
            match trace.channels.get(k) {
                Some(yk) if !yk.is_empty() && yk.len() == trace.time.len() => {
                    let tq: Vec<f64> = s.t.iter().map(|t| t - shift).collect();
                    let ym = resample_linear(&trace.time, yk, &tq);
                    for (i, y) in s.y.iter().enumerate() {
                        let v = s.factor * (s.gain * ym[i] + s.offset - y);
                        r.push(if v.is_finite() { v } else { BIG });
                    }
                }
                _ => r.extend(std::iter::repeat_n(BIG, s.t.len())),
            }
        }
        r
    }
}

// --------------------------------------------------------------------------------------------- linear algebra

/// Inverse of a small dense matrix by Gauss–Jordan elimination with partial pivoting.
fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for c in 0..n {
        let mut piv = c;
        for r in c + 1..n {
            if m[r][c].abs() > m[piv][c].abs() {
                piv = r;
            }
        }
        if m[piv][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, piv);
        let d = m[c][c];
        for x in m[c].iter_mut() {
            *x /= d;
        }
        for r in 0..n {
            if r != c {
                let f = m[r][c];
                if f != 0.0 {
                    let row_c = m[c].clone();
                    for (x, y) in m[r].iter_mut().zip(row_c.iter()) {
                        *x -= f * y;
                    }
                }
            }
        }
    }
    Some(m.into_iter().map(|r| r[n..].to_vec()).collect())
}

fn solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let inv = invert(a)?;
    Some(inv.iter().map(|row| row.iter().zip(b.iter()).map(|(x, y)| x * y).sum()).collect())
}

/// Two-sided 97.5 % quantile of Student's t distribution (Cornish–Fisher expansion about the normal quantile).
pub fn student_t_975(dof: f64) -> f64 {
    const SMALL: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ];
    let z = 1.959_963_984_540_054_f64;
    if !(dof > 0.0) {
        return f64::NAN;
    }
    if dof <= 30.0 {
        let i = (dof.round() as usize).clamp(1, 30);
        return SMALL[i - 1];
    }
    let (z3, z5, z7, z9) = (z.powi(3), z.powi(5), z.powi(7), z.powi(9));
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0;
    z + g1 / dof + g2 / (dof * dof) + g3 / dof.powi(3) + g4 / dof.powi(4)
}

// --------------------------------------------------------------------------------------------- time alignment

/// Lag `τ` [s] (within ± `max_lag`) that best aligns `b` to `a`: the minimum of `Σ (a(t) − b(t − τ))²` over the
/// samples of `a` (linear interpolation, parabolic refinement). `τ > 0`: `b` is delayed against `a`.
pub fn estimate_lag(ta: &[f64], a: &[f64], tb: &[f64], b: &[f64], max_lag: f64) -> f64 {
    if ta.len() < 3 || tb.len() < 3 || !(max_lag > 0.0) {
        return 0.0;
    }
    let steps = 400usize;
    let mut best = (f64::INFINITY, 0usize);
    let mut costs = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let lag = -max_lag + 2.0 * max_lag * s as f64 / steps as f64;
        let tq: Vec<f64> = ta.iter().map(|t| t - lag).collect();
        let bi = resample_linear(tb, b, &tq);
        let c: f64 = a.iter().zip(bi.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
        costs.push(c);
        if c < best.0 {
            best = (c, s);
        }
    }
    let k = best.1;
    let h = 2.0 * max_lag / steps as f64;
    let lag0 = -max_lag + h * k as f64;
    if k == 0 || k == steps {
        return lag0;
    }
    let (c0, c1, c2) = (costs[k - 1], costs[k], costs[k + 1]);
    let denom = c0 - 2.0 * c1 + c2;
    if denom.abs() < 1e-300 {
        return lag0;
    }
    lag0 + 0.5 * h * (c0 - c2) / denom
}

// --------------------------------------------------------------------------------------------- fitter

struct Fitter<'a> {
    prob: &'a Problem,
    model: &'a mut dyn FnMut(&[f64]) -> Result<ModelTrace, String>,
    evals: usize,
    err: Option<String>,
    cancel: Option<&'a AtomicBool>,
}

impl<'a> Fitter<'a> {
    fn cancelled(&self) -> bool {
        self.cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false)
    }

    fn run_model(&mut self, phys_model: &[f64]) -> Option<ModelTrace> {
        if self.cancelled() {
            self.err = Some("calibration cancelled".into());
            return None;
        }
        self.evals += 1;
        match (self.model)(phys_model) {
            Ok(t) => Some(t),
            Err(e) => {
                if self.err.is_none() {
                    self.err = Some(e);
                }
                None
            }
        }
    }

    fn phys_all(&self, u: &[f64]) -> Vec<f64> {
        (0..self.prob.n_params()).map(|k| self.prob.phys(k, u[k])).collect()
    }

    /// Residuals and model trace at unit coordinates `u`.
    fn eval(&mut self, u: &[f64]) -> Option<(Vec<f64>, ModelTrace)> {
        let phys = self.phys_all(u);
        let np = self.prob.params.len();
        let trace = self.run_model(&phys[..np])?;
        let shift = if self.prob.shift.is_some() { phys[np] } else { 0.0 };
        let r = self.prob.residuals(&trace, shift);
        Some((r, trace))
    }

    fn cost_of(r: &[f64]) -> f64 {
        r.iter().map(|v| v * v).sum()
    }

    fn cost(&mut self, u: &[f64]) -> f64 {
        match self.eval(u) {
            Some((r, _)) => Self::cost_of(&r),
            None => BIG,
        }
    }

    /// Jacobian columns `∂r/∂u_j` (finite differences; central when `central`).
    fn jacobian(&mut self, u: &[f64], r0: &[f64], trace0: &ModelTrace, central: bool) -> Option<Vec<Vec<f64>>> {
        let n = self.prob.n_params();
        let np = self.prob.params.len();
        let h = if central { 1e-4 } else { 1e-5 };
        let mut cols = Vec::with_capacity(n);
        for j in 0..n {
            let (up, um, step) = {
                let mut up = u.to_vec();
                let mut um = u.to_vec();
                let step;
                if central {
                    up[j] = (u[j] + h).min(1.0);
                    um[j] = (u[j] - h).max(0.0);
                    step = up[j] - um[j];
                } else if u[j] + h <= 1.0 {
                    up[j] = u[j] + h;
                    um[j] = u[j];
                    step = h;
                } else {
                    up[j] = u[j];
                    um[j] = u[j] - h;
                    step = h;
                }
                (up, um, step)
            };
            if step <= 0.0 {
                cols.push(vec![0.0; r0.len()]);
                continue;
            }
            let eval_at = |this: &mut Fitter, uu: &[f64]| -> Option<Vec<f64>> {
                if j >= np {
                    // time offset: only the resampling changes
                    let shift = this.prob.phys(j, uu[j]);
                    Some(this.prob.residuals(trace0, shift))
                } else {
                    this.eval(uu).map(|(r, _)| r)
                }
            };
            let rp = if (up[j] - u[j]).abs() < 1e-300 { r0.to_vec() } else { eval_at(self, &up)? };
            let rm = if (um[j] - u[j]).abs() < 1e-300 { r0.to_vec() } else { eval_at(self, &um)? };
            cols.push(rp.iter().zip(rm.iter()).map(|(a, b)| (a - b) / step).collect());
        }
        Some(cols)
    }

    fn cost_grad(&mut self, u: &[f64]) -> (f64, Vec<f64>) {
        let n = u.len();
        let Some((r, trace)) = self.eval(u) else { return (BIG, vec![0.0; n]) };
        let f = Self::cost_of(&r);
        match self.jacobian(u, &r, &trace, false) {
            Some(cols) => {
                let g: Vec<f64> =
                    cols.iter().map(|c| 2.0 * c.iter().zip(r.iter()).map(|(a, b)| a * b).sum::<f64>()).collect();
                (f, g)
            }
            None => (BIG, vec![0.0; n]),
        }
    }

    /// Damped Gauss–Newton on the unit cube.
    fn levenberg_marquardt(&mut self, u0: &[f64], budget: usize) -> Vec<f64> {
        let n = u0.len();
        let mut u = u0.to_vec();
        let Some((mut r, mut trace)) = self.eval(&u) else { return u };
        let mut cost = Self::cost_of(&r);
        let mut lambda = 1e-3;
        let start = self.evals;
        while self.evals - start + n + 2 < budget {
            let Some(cols) = self.jacobian(&u, &r, &trace, false) else { break };
            let mut jtj = vec![vec![0.0; n]; n];
            let mut g = vec![0.0; n];
            for a in 0..n {
                for b in a..n {
                    let s: f64 = cols[a].iter().zip(cols[b].iter()).map(|(x, y)| x * y).sum();
                    jtj[a][b] = s;
                    jtj[b][a] = s;
                }
                g[a] = cols[a].iter().zip(r.iter()).map(|(x, y)| x * y).sum();
            }
            let mut improved = false;
            for _ in 0..8 {
                let mut m = jtj.clone();
                for (a, row) in m.iter_mut().enumerate() {
                    row[a] += lambda * jtj[a][a].max(1e-12);
                }
                let neg: Vec<f64> = g.iter().map(|v| -v).collect();
                let Some(step) = solve(&m, &neg) else {
                    lambda *= 10.0;
                    continue;
                };
                let un: Vec<f64> = u.iter().zip(step.iter()).map(|(a, b)| (a + b).clamp(0.0, 1.0)).collect();
                let Some((rn, tn)) = self.eval(&un) else { return u };
                let cn = Self::cost_of(&rn);
                if cn < cost {
                    let rel = (cost - cn) / cost.max(1e-300);
                    u = un;
                    r = rn;
                    trace = tn;
                    cost = cn;
                    lambda = (lambda / 3.0).max(1e-12);
                    improved = true;
                    if rel < 1e-13 {
                        return u;
                    }
                    break;
                }
                lambda *= 4.0;
            }
            if !improved {
                break;
            }
        }
        u
    }
}

fn nan_safe(v: f64) -> f64 {
    if v.is_finite() { v } else { BIG }
}

// --------------------------------------------------------------------------------------------- driver

fn run_optimizer(
    fit: &mut Fitter,
    setup: &CalSetup,
    u0: &[f64],
    log: &mut Vec<String>,
) -> Result<(Vec<f64>, String), String> {
    let n = u0.len();
    let lo = vec![0.0; n];
    let hi = vec![1.0; n];
    let budget = setup.max_evals.max(10 * (n + 1));
    let polish = |fit: &mut Fitter, x0: &[f64], evals: usize| -> Vec<f64> {
        let cfg = LbfgsbConfig { max_iter: 200, m: 8, gtol: 1e-10, ftol: 1e-14, max_evals: (evals / (n + 1)).max(5) };
        let res = minimize_box(x0, &lo, &hi, &cfg, &mut |x: &[f64]| fit.cost_grad(x));
        if nan_safe(res.f) < BIG { res.x } else { x0.to_vec() }
    };
    match setup.method {
        CalMethod::NelderMead => {
            let res = nelder_mead_box(u0, &lo, &hi, budget, 1e-12, &mut |x: &[f64]| fit.cost(x));
            Ok((res.x, "Nelder-Mead".into()))
        }
        CalMethod::LbfgsB => Ok((polish(fit, u0, budget), "L-BFGS-B (finite-difference Gauss-Newton gradient)".into())),
        CalMethod::LevenbergMarquardt => Ok((fit.levenberg_marquardt(u0, budget), "Levenberg-Marquardt".into())),
        CalMethod::BayesOpt | CalMethod::Adjoint => {
            if setup.method == CalMethod::Adjoint {
                log.push("the adjoint path needs a project model: using finite-difference L-BFGS-B".into());
                return Ok((polish(fit, u0, budget), "L-BFGS-B (finite-difference Gauss-Newton gradient)".into()));
            }
            let vars: Vec<DesignVar> = (0..n)
                .map(|k| DesignVar {
                    param: format!("u{k}"),
                    kind: VarKind::Continuous { lo: 0.0, hi: 1.0, log_scale: false },
                    unit: String::new(),
                    initial: Some(u0[k]),
                })
                .collect();
            let bo = OptSetup {
                vars,
                objectives: vec![Objective {
                    name: "misfit".into(),
                    expr: String::new(),
                    goal: OptGoal::Minimize,
                    weight: 1.0,
                    unit: String::new(),
                }],
                constraints: Vec::new(),
                settings: OptSettings {
                    method: OptMethod::BayesianOpt,
                    max_evals: budget.min(120),
                    doe_samples: (2 * (n + 1)).max(8),
                    seed: setup.seed,
                    deterministic: true,
                    ..OptSettings::default()
                },
            };
            let res = crate::opt::optimize_fn(&bo, |x: &[f64]| {
                let c = fit.cost(x);
                Ok((vec![c], vec![]))
            })?;
            let best = res
                .best_index
                .and_then(|i| res.candidates.get(i))
                .or_else(|| {
                    res.candidates.iter().filter(|c| c.objectives.first().is_some_and(|v| v.is_finite())).min_by(
                        |a, b| a.objectives[0].partial_cmp(&b.objectives[0]).unwrap_or(std::cmp::Ordering::Equal),
                    )
                })
                .ok_or_else(|| "Bayesian optimization returned no candidate".to_string())?;
            let x: Vec<f64> = best.params.iter().map(|v| v.clamp(0.0, 1.0)).collect();
            // local refinement of the global result
            let x = polish(fit, &x, budget / 2);
            Ok((x, "Bayesian optimization + L-BFGS-B".into()))
        }
        CalMethod::Auto => {
            let res = nelder_mead_box(u0, &lo, &hi, (budget / 3).max(20 * n), 1e-9, &mut |x: &[f64]| fit.cost(x));
            let x = polish(fit, &res.x, budget);
            Ok((x, "Nelder-Mead + L-BFGS-B".into()))
        }
    }
}

fn finish(
    prob: &Problem,
    setup: &CalSetup,
    fit: &mut Fitter,
    u: &[f64],
    u0: &[f64],
    method_used: String,
    mut log: Vec<String>,
) -> Result<CalResult, String> {
    let (r, trace) = fit
        .eval(u)
        .ok_or_else(|| fit.err.clone().unwrap_or_else(|| "model evaluation failed at the optimum".into()))?;
    let cost = Fitter::cost_of(&r);
    let n_p = prob.n_params();
    let n_s = r.len();
    let dof = n_s as i64 - n_p as i64;
    // per channel statistics at the optimum
    let phys = fit.phys_all(u);
    let np = prob.params.len();
    let shift = if prob.shift.is_some() { phys[np] } else { 0.0 };
    let mut ch_fits = Vec::new();
    for (k, s) in prob.series.iter().enumerate() {
        let tq: Vec<f64> = s.t.iter().map(|t| t - shift).collect();
        let ym = trace
            .channels
            .get(k)
            .map(|y| resample_linear(&trace.time, y, &tq))
            .unwrap_or_else(|| vec![f64::NAN; s.t.len()]);
        let n = s.t.len() as f64;
        let err: Vec<f64> = ym.iter().zip(s.y.iter()).map(|(m, y)| s.gain * m + s.offset - y).collect();
        let sse: f64 = err.iter().map(|e| e * e).sum();
        let mean_y = s.y.iter().sum::<f64>() / n;
        let sst: f64 = s.y.iter().map(|y| (y - mean_y) * (y - mean_y)).sum();
        let rmse = (sse / n).sqrt();
        ch_fits.push(ChannelFit {
            measured: prob.names[k].0.clone(),
            model: prob.names[k].1.clone(),
            n: s.t.len(),
            rmse,
            nrmse: rmse / s.scale,
            bias: err.iter().sum::<f64>() / n,
            max_abs_err: err.iter().fold(0.0f64, |m, e| m.max(e.abs())),
            r2: if sst > 0.0 { 1.0 - sse / sst } else { f64::NAN },
        });
    }
    // covariance from the central-difference Jacobian
    let mut cov_phys: Vec<Vec<f64>> = Vec::new();
    let mut corr: Vec<Vec<f64>> = Vec::new();
    let mut se = vec![f64::NAN; n_p];
    if dof > 0
        && let Some(cols) = fit.jacobian(u, &r, &trace, true)
    {
        let mut jtj = vec![vec![0.0; n_p]; n_p];
        for a in 0..n_p {
            for b in 0..n_p {
                jtj[a][b] = cols[a].iter().zip(cols[b].iter()).map(|(x, y)| x * y).sum();
            }
        }
        // parameters pinned to a bound have no usable column: leave them out of the inversion
        let free: Vec<usize> = (0..n_p).filter(|&k| u[k] > 1e-9 && u[k] < 1.0 - 1e-9).collect();
        if free.is_empty() {
            log.push("all parameters sit on a bound: no confidence intervals".into());
        } else {
            let sub: Vec<Vec<f64>> = free.iter().map(|&a| free.iter().map(|&b| jtj[a][b]).collect()).collect();
            match invert(&sub) {
                Some(inv) => {
                    let s2 = cost / dof as f64;
                    cov_phys = vec![vec![f64::NAN; n_p]; n_p];
                    for (ia, &a) in free.iter().enumerate() {
                        for (ib, &b) in free.iter().enumerate() {
                            let c = s2 * inv[ia][ib] * prob.dp_du(a, u[a]) * prob.dp_du(b, u[b]);
                            cov_phys[a][b] = c;
                        }
                        se[a] = cov_phys[a][a].max(0.0).sqrt();
                    }
                    corr = vec![vec![f64::NAN; n_p]; n_p];
                    for &a in &free {
                        for &b in &free {
                            let d = (cov_phys[a][a] * cov_phys[b][b]).sqrt();
                            corr[a][b] = if d > 0.0 { cov_phys[a][b] / d } else { f64::NAN };
                        }
                    }
                }
                None => log.push(
                    "JtJ is singular: the parameters are not identifiable from these data (no confidence intervals)"
                        .into(),
                ),
            }
        }
    } else if dof <= 0 {
        log.push("no degrees of freedom left (samples <= parameters): no confidence intervals".into());
    }
    let tq = student_t_975(dof.max(1) as f64);
    let mut fits: Vec<CalParamFit> = Vec::new();
    for k in 0..n_p {
        let (name, unit) = if k < np {
            (prob.params[k].name.clone(), prob.params[k].unit.clone())
        } else {
            ("time_offset".to_string(), "s".to_string())
        };
        let v = phys[k];
        let half = tq * se[k];
        fits.push(CalParamFit {
            name,
            unit,
            initial: prob.phys(k, u0[k]),
            value: v,
            std_err: se[k],
            ci_lo: v - half,
            ci_hi: v + half,
            at_bound: u[k] < 1e-6 || u[k] > 1.0 - 1e-6,
        });
    }
    let time_offset = if prob.shift.is_some() { fits.pop() } else { None };
    if fits.iter().any(|f| f.at_bound) {
        log.push("a parameter sits on its bound: widen the range or check the model / data".into());
    }
    let _ = setup;
    Ok(CalResult {
        params: fits,
        time_offset,
        channels: ch_fits,
        cost,
        nrmse_total: cost.sqrt(),
        n_samples: n_s,
        dof,
        covariance: cov_phys,
        correlation: corr,
        evals: fit.evals,
        method_used,
        log,
    })
}

/// Calibrates `model` (a closure returning the simulated channels for a parameter vector in the order of
/// [`CalSetup::params`]) against `data`.
pub fn calibrate(
    setup: &CalSetup,
    data: &DaqFile,
    model: &mut dyn FnMut(&[f64]) -> Result<ModelTrace, String>,
    cancel: Option<&AtomicBool>,
) -> Result<CalResult, String> {
    let prob = build_problem(setup, data)?;
    calibrate_problem(&prob, setup, model, cancel)
}

/// As [`calibrate`] for a prepared [`Problem`].
pub fn calibrate_problem(
    prob: &Problem,
    setup: &CalSetup,
    model: &mut dyn FnMut(&[f64]) -> Result<ModelTrace, String>,
    cancel: Option<&AtomicBool>,
) -> Result<CalResult, String> {
    let np = prob.params.len();
    let mut log: Vec<String> = Vec::new();
    let mut u0: Vec<f64> = (0..np)
        .map(|k| match prob.params[k].initial {
            Some(v) => prob.unit_of(k, v),
            None => 0.5,
        })
        .collect();
    if prob.shift.is_some() {
        u0.push(0.5);
    }
    let mut fit = Fitter { prob, model, evals: 0, err: None, cancel };
    // seed the time offset from a cross-correlation of the first channel
    if let Some(m) = prob.shift {
        if let Some((r0, trace0)) = fit.eval(&u0) {
            let _ = r0;
            if let (Some(s0), Some(y0)) = (prob.series.first(), trace0.channels.first()) {
                let ym: Vec<f64> = y0.iter().map(|v| s0.gain * v + s0.offset).collect();
                let lag = estimate_lag(&s0.t, &s0.y, &trace0.time, &ym, m);
                u0[np] = prob.unit_of(np, lag);
                log.push(format!("time offset seeded at {lag:.6e} s by cross-correlation"));
            }
        }
    }
    let Some((r_init, _)) = fit.eval(&u0) else {
        return Err(format!("the model failed at the initial parameters: {}", fit.err.clone().unwrap_or_default()));
    };
    let cost0 = Fitter::cost_of(&r_init);
    let (u_best, method_used) = run_optimizer(&mut fit, setup, &u0, &mut log)?;
    if let Some(e) = &fit.err {
        log.push(format!("a model evaluation failed during the search: {e}"));
        fit.err = None;
    }
    // never return a point worse than the start
    let c_best = fit.cost(&u_best);
    let (u_final, method_used) = if c_best <= cost0 {
        (u_best, method_used)
    } else {
        log.push("the search did not improve on the initial parameters".into());
        (u0.clone(), method_used)
    };
    finish(prob, setup, &mut fit, &u_final, &u0, method_used, log)
}

// --------------------------------------------------------------------------------------------- project models

/// Runs `project` with the case parameters overridden and returns the mapped model channels.
fn project_model(project: &Project, setup: &CalSetup, cancel: &AtomicBool, p: &[f64]) -> Result<ModelTrace, String> {
    let overrides: Vec<(String, f64)> =
        setup.params.iter().zip(p.iter()).map(|(cp, v)| (cp.name.clone(), *v)).collect();
    let eval_opts = EvalOptions { selected_channels: None, compute_cad_kpis: false };
    let res = crate::run::run_eval_single_with_options(
        project,
        &EvalRequest { id: 0, overrides, mode: EvalMode::KpiOnly },
        &eval_opts,
        cancel,
    );
    if let Some(e) = &res.error {
        return Err(e.clone());
    }
    let mut channels = Vec::with_capacity(setup.channels.len());
    for ch in &setup.channels {
        let (_, _, vals) = crate::opt::kpi::resolve_channel(&res, &ch.model)?;
        channels.push(vals.to_vec());
    }
    Ok(ModelTrace { time: res.time.clone(), channels })
}

/// Checks that the parameters are case parameters of `project` and that the model channels exist in a first run.
pub fn check_project(project: &Project, setup: &CalSetup, cancel: &AtomicBool) -> Result<(), String> {
    validate_setup(setup)?;
    for p in &setup.params {
        if !project.cases.params.iter().any(|c| c.name == p.name) {
            let names: Vec<String> = project.cases.params.iter().map(|c| c.name.clone()).collect();
            return Err(format!(
                "'{}' is not a case parameter of the model (case parameters: {}); bind the attribute to [{}] first",
                p.name,
                names.join(", "),
                p.name
            ));
        }
    }
    let start: Vec<f64> = setup
        .params
        .iter()
        .map(|p| p.initial.unwrap_or(if p.log_scale { (p.lo * p.hi).sqrt() } else { 0.5 * (p.lo + p.hi) }))
        .collect();
    project_model(project, setup, cancel, &start).map(|_| ())
}

/// Calibrates the case parameters of `project` against `data`.
pub fn calibrate_project(
    project: &Project,
    data: &DaqFile,
    setup: &CalSetup,
    cancel: &AtomicBool,
) -> Result<CalResult, String> {
    let prob = build_problem(setup, data)?;
    check_project(project, setup, cancel)?;
    let mut pre_log: Vec<String> = Vec::new();
    let mut warm: Option<Vec<f64>> = None;
    if setup.method == CalMethod::Adjoint {
        match adjoint_fit(project, &prob, setup, cancel) {
            Ok((vals, label)) => {
                pre_log.push(format!("exact-gradient search finished ({label})"));
                warm = Some(vals);
            }
            Err(e) => pre_log.push(format!("adjoint path unavailable ({e}); using finite-difference L-BFGS-B")),
        }
    }
    let mut s2 = setup.clone();
    if setup.method == CalMethod::Adjoint {
        s2.method = CalMethod::LbfgsB;
        if let Some(w) = &warm {
            for (p, v) in s2.params.iter_mut().zip(w.iter()) {
                p.initial = Some(v.clamp(p.lo, p.hi));
            }
        }
    }
    let mut model = |p: &[f64]| project_model(project, setup, cancel, p);
    let mut res = calibrate_problem(&prob, &s2, &mut model, Some(cancel))?;
    if setup.method == CalMethod::Adjoint {
        res.method_used = if warm.is_some() {
            "adjoint L-BFGS-B (engine) + finite-difference refinement".into()
        } else {
            res.method_used
        };
        for l in pre_log.into_iter().rev() {
            res.log.insert(0, l);
        }
        // the polish started from the adjoint optimum, so its "initial" values are the adjoint result: restore the user's
        for (f, p) in res.params.iter_mut().zip(setup.params.iter()) {
            if let Some(v) = p.initial {
                f.initial = v;
            }
        }
    }
    Ok(res)
}

/// Misfit as a measurement expression of at most `m` sampled terms per channel, minimized by the optimization engine.
fn adjoint_fit(
    project: &Project,
    prob: &Problem,
    setup: &CalSetup,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, String), String> {
    if setup.max_time_shift.is_some() {
        return Err("a fitted time offset is not part of the adjoint objective".into());
    }
    let m = 24usize;
    let mut terms: Vec<String> = Vec::new();
    for (k, s) in prob.series.iter().enumerate() {
        let n = s.t.len();
        let take = m.min(n);
        let idx: Vec<usize> = (0..take).map(|i| if take == 1 { 0 } else { i * (n - 1) / (take - 1) }).collect();
        let ch = &setup.channels[k];
        let w = ch.weight / setup.channels.iter().map(|c| c.weight).sum::<f64>() / take as f64;
        for &i in &idx {
            terms.push(format!(
                "{w:e} * (({:e} * at_time(\"{}\", {:e}) + {:e} - {:e}) / {:e})^2",
                s.gain, ch.model, s.t[i], s.offset, s.y[i], s.scale
            ));
        }
    }
    let expr = terms.join(" + ");
    let vars: Vec<DesignVar> = setup
        .params
        .iter()
        .map(|p| DesignVar {
            param: p.name.clone(),
            kind: VarKind::Continuous { lo: p.lo, hi: p.hi, log_scale: p.log_scale },
            unit: String::new(),
            initial: p.initial,
        })
        .collect();
    let os = OptSetup {
        vars,
        objectives: vec![Objective {
            name: "calibration misfit".into(),
            expr,
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: Vec::new(),
        settings: OptSettings {
            method: OptMethod::LbfgsB,
            use_gradients: GradMode::Auto,
            max_evals: setup.max_evals.max(20),
            seed: setup.seed,
            ..OptSettings::default()
        },
    };
    let res = crate::opt::engine::run_optimization_with_setup(project, &os, cancel, None)?;
    let idx = res.best_index.ok_or_else(|| "the optimization engine found no feasible candidate".to_string())?;
    let cand = res.candidates.get(idx).ok_or_else(|| "best candidate index out of range".to_string())?;
    if cand.params.len() != setup.params.len() || cand.params.iter().any(|v| !v.is_finite()) {
        return Err("the engine returned invalid parameters".into());
    }
    Ok((cand.params.clone(), res.method_used.clone()))
}

// --------------------------------------------------------------------------------------------- LUT export

fn parse_indices(name: &str) -> Option<(String, Vec<usize>)> {
    let b = name.find('[')?;
    let base = name[..b].to_string();
    let mut idx = Vec::new();
    let mut rest = &name[b..];
    while let Some(stripped) = rest.strip_prefix('[') {
        let e = stripped.find(']')?;
        idx.push(stripped[..e].trim().parse::<usize>().ok()?);
        rest = &stripped[e + 1..];
    }
    if rest.is_empty() && !idx.is_empty() { Some((base, idx)) } else { None }
}

/// Builds the E1 lookup tables of [`CalSetup::luts`] from the fitted parameters named `table[i]...`.
/// Breakpoints without a fitted parameter keep the neighbouring fitted value (nearest index); a table without
/// any fitted parameter is an error.
pub fn export_luts(setup: &CalSetup, result: &CalResult) -> Result<Vec<TableAsset>, String> {
    let mut out = Vec::new();
    for lut in &setup.luts {
        let dims: Vec<usize> = lut.axes.iter().map(|a| a.coords.len()).collect();
        if dims.is_empty() || dims.len() > 3 {
            return Err(format!("table '{}': 1 to 3 axes are supported", lut.name));
        }
        let total: usize = dims.iter().product();
        let mut vals: Vec<Option<f64>> = vec![None; total];
        for p in &result.params {
            if let Some((base, idx)) = parse_indices(&p.name)
                && base == lut.name
                && idx.len() == dims.len()
                && idx.iter().zip(dims.iter()).all(|(i, d)| i < d)
            {
                let mut flat = 0usize;
                for (i, d) in idx.iter().zip(dims.iter()) {
                    flat = flat * d + i;
                }
                vals[flat] = Some(p.value);
            }
        }
        if vals.iter().all(|v| v.is_none()) {
            return Err(format!(
                "no fitted parameter belongs to table '{}' (expected names like {}[0])",
                lut.name, lut.name
            ));
        }
        // fill gaps by the nearest fitted flat index
        let known: Vec<usize> = (0..total).filter(|&i| vals[i].is_some()).collect();
        let filled: Vec<f64> = (0..total)
            .map(|i| match vals[i] {
                Some(v) => v,
                None => {
                    let nearest = known.iter().copied().min_by_key(|&k| k.abs_diff(i)).unwrap_or(0);
                    vals[nearest].unwrap_or(0.0)
                }
            })
            .collect();
        let t = TableAsset {
            name: lut.name.clone(),
            description: format!("calibrated from measurement ({})", result.method_used),
            axes: lut.axes.clone(),
            values: filled,
            value_unit: lut.value_unit.clone(),
            interp: lut.interp,
            extrap: lut.extrap,
        };
        t.validate()?;
        out.push(t);
    }
    Ok(out)
}

/// Adds or replaces `tables` in the project's table library.
pub fn install_tables(project: &mut Project, tables: Vec<TableAsset>) {
    for t in tables {
        if let Some(existing) = project.tables.iter_mut().find(|x| x.name == t.name) {
            *existing = t;
        } else {
            project.tables.push(t);
        }
    }
}

/// Bins measured samples `(x, y)` into `n_bins` uniform bins and returns the bin-mean 1-D lookup table (empty bins are
/// interpolated from their neighbours). Use it to turn a measured map (efficiency vs speed, resistance vs temperature)
/// into an E1 table without fitting.
pub fn measured_lut_1d(
    name: &str,
    axis_name: &str,
    axis_unit: &str,
    x: &[f64],
    y: &[f64],
    n_bins: usize,
    value_unit: &str,
) -> Result<TableAsset, String> {
    let n = x.len().min(y.len());
    if n < 2 || n_bins < 2 {
        return Err("need at least 2 samples and 2 bins".into());
    }
    let pts: Vec<(f64, f64)> = (0..n).filter(|&i| x[i].is_finite() && y[i].is_finite()).map(|i| (x[i], y[i])).collect();
    let (xmin, xmax) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p.0), a.1.max(p.0)));
    if !(xmax > xmin) {
        return Err("the x samples have no spread".into());
    }
    let h = (xmax - xmin) / (n_bins - 1) as f64;
    let mut sum = vec![0.0; n_bins];
    let mut cnt = vec![0usize; n_bins];
    for (xv, yv) in &pts {
        let k = (((xv - xmin) / h).round() as usize).min(n_bins - 1);
        sum[k] += yv;
        cnt[k] += 1;
    }
    let xs: Vec<f64> = (0..n_bins).map(|k| xmin + h * k as f64).collect();
    let known: Vec<usize> = (0..n_bins).filter(|&k| cnt[k] > 0).collect();
    let mut ys = vec![0.0; n_bins];
    for k in 0..n_bins {
        if cnt[k] > 0 {
            ys[k] = sum[k] / cnt[k] as f64;
        } else {
            let lo = known.iter().rev().find(|&&q| q < k).copied();
            let hi = known.iter().find(|&&q| q > k).copied();
            ys[k] = match (lo, hi) {
                (Some(a), Some(b)) => {
                    let (ya, yb) = (sum[a] / cnt[a] as f64, sum[b] / cnt[b] as f64);
                    ya + (yb - ya) * (k - a) as f64 / (b - a) as f64
                }
                (Some(a), None) => sum[a] / cnt[a] as f64,
                (None, Some(b)) => sum[b] / cnt[b] as f64,
                (None, None) => 0.0,
            };
        }
    }
    TableAsset::new_1d(name, axis_name, axis_unit, xs, ys, value_unit, TableInterp::Linear, TableExtrap::Clamp)
}

/// Prefix of the project tables that carry measured data (see [`daq_from_tables`]).
pub const MEASURED_TABLE_PREFIX: &str = "meas_";

/// Measured data stored in the project: every 1-D table named `meas_<channel>` (axis: time [s]) becomes a channel
/// `<channel>` of a [`DaqFile`]. An example can ship its "measurement" this way, so that the calibration runs without an
/// external file.
pub fn daq_from_tables(project: &Project, prefix: &str) -> Result<DaqFile, String> {
    use crate::daq::{DaqChannel, DaqFormat, DaqGroup};
    let mut chans = Vec::new();
    for t in &project.tables {
        let Some(name) = t.name.strip_prefix(prefix) else { continue };
        if t.axes.len() != 1 {
            continue;
        }
        chans.push(DaqChannel::new(name, t.value_unit.clone(), t.values.clone()).with_time(t.axes[0].coords.clone()));
    }
    if chans.is_empty() {
        return Err(format!("the project has no 1-D table named '{prefix}<channel>' with measured data"));
    }
    let mut f = DaqFile::new(DaqFormat::Csv, "project tables");
    f.groups.push(DaqGroup { name: "measurement".into(), channels: chans, props: Default::default() });
    Ok(f)
}

fn alnum_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// Guided setup: maps every measured channel to the model result channel of the same name (`Component.channel`;
/// case, blanks, dots and underscores ignored; a unique channel name without the component also matches) and fits every
/// case parameter of `project` within a factor `span` (>1) around its current value on a log scale. `result` is any
/// result of the project (it provides the channel list). Returns the setup and the log of the choices.
pub fn guide_setup(
    project: &Project,
    data: &DaqFile,
    result: &crate::run::CaseResult,
    span: f64,
) -> Result<(CalSetup, Vec<String>), String> {
    if !(span > 1.0) {
        return Err("span must be > 1".into());
    }
    let mut log = Vec::new();
    let mut setup = CalSetup::default();
    for (g, c) in data.channels() {
        let mkey = alnum_key(&c.name);
        let full = |k: usize| alnum_key(&format!("{}{}", result.channels[k].comp, result.channels[k].name));
        let mut hit: Vec<usize> = (0..result.channels.len()).filter(|&k| full(k) == mkey).collect();
        if hit.is_empty() {
            hit = (0..result.channels.len()).filter(|&k| alnum_key(&result.channels[k].name) == mkey).collect();
        }
        if hit.len() == 1 {
            let m = &result.channels[hit[0]];
            let q = format!("{}.{}", m.comp, m.name);
            log.push(format!("measured '{}/{}' -> model channel '{q}'", g.name, c.name));
            let mut ch = CalChannel::new(&c.name, &q);
            if c.unit == "degC" || c.unit == "°C" || c.unit == "C" {
                if m.unit == "K" {
                    ch.offset = -273.15;
                }
            }
            setup.channels.push(ch);
        } else if hit.is_empty() {
            log.push(format!("measured '{}/{}': no model channel of that name, left out", g.name, c.name));
        } else {
            log.push(format!(
                "measured '{}/{}': {} model channels match, left out (name it 'Component.channel')",
                g.name,
                c.name,
                hit.len()
            ));
        }
    }
    if setup.channels.is_empty() {
        return Err("no measured channel matches a model result channel".into());
    }
    for cp in &project.cases.params {
        let Some(v) = cp.values.first().copied() else { continue };
        if v > 0.0 && v.is_finite() {
            let mut p = CalParam::new(&cp.name, v / span, v * span).with_initial(v).log();
            p.unit = cp.unit.clone();
            log.push(format!("fit case parameter '{}' in [{:.4}, {:.4}] {}", cp.name, p.lo, p.hi, cp.unit));
            setup.params.push(p);
        }
    }
    if setup.params.is_empty() {
        return Err("the project has no positive case parameter to fit (bind attributes to [name] first)".into());
    }
    Ok((setup, log))
}
