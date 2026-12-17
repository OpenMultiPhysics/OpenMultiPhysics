//! Surrogate tournament: cross-validated selection of the best surrogate class and input subset of one response,
//! scored by the cross-validated R² (CV R²), after Most & Will (2008, 2011).
//!
//! Given samples `(x_i, y_i)` of one response, the best surrogate is found by a tournament:
//!
//! 1. Inputs are scaled to the unit cube by the sample range.
//! 2. For every candidate model class (polynomial of degree 1 / 2 / 3, moving least squares,
//!    ordinary Kriging, universal-trend Gaussian process, polynomial chaos, thin-plate and Gaussian RBF)
//!    the **cross-validated R² (CV R²)** is estimated by `k`-fold cross validation, with the same folds for
//!    every model:
//!    `CV R² = 1 - SSE_cv / SST`, `SSE_cv = sum_i (y_i - yhat_{-fold(i)}(x_i))^2`, `SST = sum_i (y_i - ybar)^2`
//!    (clamped to `[0, 1]`; the raw value is the cross-validated `Q^2`).
//! 3. Input filtering: forward selection adds the input (or, when no single input helps, the pair of inputs) that
//!    raises the best CV R² by at least `min_gain` (selection uses the cheap `selection_models`); the final
//!    tournament over all models runs on the selected inputs and is compared with the all-input
//!    tournament.
//! 4. The winner is the model with the largest CV R² (ties within `tie_tol` go to the earlier, simpler model).
//! 5. The CV R² importance of input `i` is the loss of CV R² when it is removed from the final subset,
//!    `CV R²(S) - CV R²(S \ {i})` (same model class, cross validated), `0` for filtered inputs. The losses are
//!    not normalized: for independent inputs they approximate the variance shares, but the cross-validation
//!    penalty of the reduced model and interactions let their sum exceed 1.
//!
//! The reported CV R² is optimistic by the selection bias of picking the best of many models; the folds are
//! reused to keep the comparison fair. A CV R² near 1 means the response is reproduced almost exactly by the
//! cross-validated meta-model; the unexplained variance `1 - CV R²` is the share that comes from noise,
//! missing inputs or too few samples.

use crate::model::Project;
use crate::opt::copula::GaussianCopula;
use crate::opt::engine::uncertain_overrides;
use crate::opt::gp::{GaussianProcess, MeanKind};
use crate::opt::kpi::eval_objective_raw;
use crate::opt::mc::sample_correlated;
use crate::opt::pce::{Pce, multi_indices};
use crate::opt::schema::{McSampler, McSetup, Objective, OptGoal};
use crate::opt::surrogate::{RbfKernel, RbfSurrogate};
use crate::run::{EvalMode, EvalOptions, EvalRequest, STOPPED, run_eval_batch_map_with_options};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Candidate meta-model class of the tournament.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MopModelKind {
    /// Linear polynomial regression.
    Linear,
    /// Full quadratic polynomial regression (total degree 2).
    Quadratic,
    /// Full cubic polynomial regression (total degree 3).
    Cubic,
    /// Moving least squares: locally weighted linear regression, Gaussian weights, bandwidth by leave-one-out.
    Mls,
    /// Ordinary Kriging (Matern-5/2 ARD GP with constant trend).
    Kriging,
    /// Gaussian process with linear trend (universal Kriging).
    Gp,
    /// Polynomial chaos expansion (Legendre, degree selected by its LOO error).
    Pce,
    /// Thin-plate-spline radial basis functions with linear tail.
    RbfTps,
    /// Gaussian radial basis functions with linear tail, shape by Rippa LOO.
    RbfGaussian,
}

impl MopModelKind {
    /// All model classes, simplest first (tie-break order).
    pub fn all() -> Vec<MopModelKind> {
        vec![
            MopModelKind::Linear,
            MopModelKind::Quadratic,
            MopModelKind::Cubic,
            MopModelKind::Mls,
            MopModelKind::Pce,
            MopModelKind::RbfTps,
            MopModelKind::RbfGaussian,
            MopModelKind::Kriging,
            MopModelKind::Gp,
        ]
    }

    pub fn label(self) -> &'static str {
        match self {
            MopModelKind::Linear => "polynomial (linear)",
            MopModelKind::Quadratic => "polynomial (quadratic)",
            MopModelKind::Cubic => "polynomial (cubic)",
            MopModelKind::Mls => "moving least squares",
            MopModelKind::Kriging => "Kriging (ordinary)",
            MopModelKind::Gp => "Gaussian process (linear trend)",
            MopModelKind::Pce => "polynomial chaos",
            MopModelKind::RbfTps => "RBF (thin plate spline)",
            MopModelKind::RbfGaussian => "RBF (Gaussian)",
        }
    }

    /// `true` for the polynomial regression classes.
    pub fn is_polynomial(self) -> bool {
        matches!(self, MopModelKind::Linear | MopModelKind::Quadratic | MopModelKind::Cubic)
    }
}

/// Settings of the surrogate tournament.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MopSettings {
    /// Cross-validation folds (leave-one-out when the sample has fewer points).
    pub folds: usize,
    pub seed: u64,
    /// Candidate models of the final tournament.
    pub models: Vec<MopModelKind>,
    /// Remove inputs that do not improve the CV R² (forward selection).
    pub filter_inputs: bool,
    /// Smallest CV R² gain that justifies adding an input.
    pub min_gain: f64,
    /// Cheap models used by the forward selection.
    pub selection_models: Vec<MopModelKind>,
    /// CV R² differences below this are ties (the earlier model wins).
    pub tie_tol: f64,
    /// Input filtering is skipped above this many inputs.
    pub max_filter_inputs: usize,
}

impl Default for MopSettings {
    fn default() -> Self {
        Self {
            folds: 5,
            seed: 42,
            models: MopModelKind::all(),
            filter_inputs: true,
            min_gain: 0.01,
            selection_models: vec![
                MopModelKind::Linear,
                MopModelKind::Quadratic,
                MopModelKind::Mls,
                MopModelKind::RbfTps,
            ],
            tie_tol: 1e-6,
            max_filter_inputs: 24,
        }
    }
}

/// Cross-validated score of one model class.
#[derive(Clone, Debug, Serialize)]
pub struct TournamentEntry {
    pub model: MopModelKind,
    pub label: String,
    /// Cross-validated R² (CV R²) clamped to `[0, 1]`.
    pub cop: f64,
    /// Raw cross-validated `Q^2` (may be negative).
    pub q2: f64,
    /// Cross-validated root-mean-square error in the units of the response.
    pub rmse: f64,
}

/// Summary of a fitted surrogate tournament.
#[derive(Clone, Debug, Serialize)]
pub struct MopResult {
    pub var_names: Vec<String>,
    pub best_model: MopModelKind,
    pub best_model_label: String,
    /// Cross-validated R² (CV R²) of the final model.
    pub cop: f64,
    pub selected_inputs: Vec<usize>,
    pub selected_names: Vec<String>,
    /// Loss of CV R² when the input is removed from the selected subset, one entry per input.
    pub cop_importance: Vec<f64>,
    /// Final tournament on the selected inputs, best first.
    pub tournament: Vec<TournamentEntry>,
    /// Best CV R² when all inputs are used (`None` when filtering is off).
    pub cop_all_inputs: Option<f64>,
    pub n_train: usize,
    pub folds: usize,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// linear algebra helpers
// ---------------------------------------------------------------------------------------------

/// Solves the symmetric positive definite system `A x = b` by Cholesky (`None` when not SPD).
fn chol_solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut l = vec![vec![0.0; n]; n];
    let max_diag = (0..n).map(|i| a[i][i]).fold(0.0f64, f64::max).max(1e-300);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 1e-14 * max_diag {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * z[k];
        }
        z[i] = s / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = z[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    Some(x)
}

// ---------------------------------------------------------------------------------------------
// fitted models
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Mls {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    y_mean: f64,
    h: f64,
}

/// Local linear fit at `xq` with Gaussian weights `exp(-r^2 / h^2)`; `skip` leaves one sample out.
fn mls_predict(xs: &[Vec<f64>], ys: &[f64], y_mean: f64, h: f64, xq: &[f64], skip: Option<usize>) -> f64 {
    let d = xq.len();
    let p = d + 1;
    let mut a = vec![vec![0.0; p]; p];
    let mut b = vec![0.0; p];
    let mut wsum = 0.0;
    let mut wy = 0.0;
    let mut phi = vec![1.0; p];
    for (i, (xi, &yi)) in xs.iter().zip(ys.iter()).enumerate() {
        if Some(i) == skip {
            continue;
        }
        let r2: f64 = xi.iter().zip(xq.iter()).map(|(u, v)| (u - v) * (u - v)).sum();
        let w = (-r2 / (h * h)).exp();
        if w < 1e-14 {
            continue;
        }
        for j in 0..d {
            phi[1 + j] = xi[j] - xq[j];
        }
        for r in 0..p {
            for c in 0..p {
                a[r][c] += w * phi[r] * phi[c];
            }
            b[r] += w * phi[r] * yi;
        }
        wsum += w;
        wy += w * yi;
    }
    if wsum < 1e-300 {
        return y_mean;
    }
    let tr = (0..p).map(|i| a[i][i]).sum::<f64>() / p as f64;
    for i in 0..p {
        a[i][i] += 1e-9 * tr;
    }
    match chol_solve(&a, &b) {
        Some(c) if c[0].is_finite() => c[0],
        _ => wy / wsum,
    }
}

fn fit_mls(x: &[Vec<f64>], y: &[f64]) -> Result<Mls, String> {
    let n = x.len();
    let d = x[0].len();
    if n < d + 3 {
        return Err("too few samples for moving least squares".into());
    }
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let base = (d as f64).sqrt();
    let mut best_h = base;
    let mut best_err = f64::INFINITY;
    for &m in &[0.04, 0.06, 0.09, 0.13, 0.2, 0.3, 0.45, 0.7, 1.1, 1.8] {
        let h = m * base;
        let mut err = 0.0;
        for i in 0..n {
            let r = y[i] - mls_predict(x, y, y_mean, h, &x[i], Some(i));
            err += r * r;
        }
        if err < best_err {
            best_err = err;
            best_h = h;
        }
    }
    Ok(Mls { x: x.to_vec(), y: y.to_vec(), y_mean, h: best_h })
}

enum Fitted {
    Poly { exps: Vec<Vec<usize>>, coef: Vec<f64> },
    Mls(Mls),
    Gp(GaussianProcess),
    Pce(Pce),
    Rbf(RbfSurrogate),
}

fn poly_basis(exps: &[Vec<usize>], x: &[f64]) -> Vec<f64> {
    exps.iter().map(|e| e.iter().zip(x.iter()).map(|(&p, &xi)| (2.0 * xi - 1.0).powi(p as i32)).product()).collect()
}

fn fit_poly(x: &[Vec<f64>], y: &[f64], degree: usize) -> Result<Fitted, String> {
    let d = x[0].len();
    let exps = multi_indices(d, degree, 1.0);
    let p = exps.len();
    if x.len() <= p {
        return Err(format!("{} samples for {p} polynomial terms", x.len()));
    }
    let mut a = vec![vec![0.0; p]; p];
    let mut b = vec![0.0; p];
    for (xi, &yi) in x.iter().zip(y.iter()) {
        let phi = poly_basis(&exps, xi);
        for r in 0..p {
            for c in 0..=r {
                a[r][c] += phi[r] * phi[c];
            }
            b[r] += phi[r] * yi;
        }
    }
    for r in 0..p {
        for c in 0..r {
            a[c][r] = a[r][c];
        }
    }
    let tr = (0..p).map(|i| a[i][i]).sum::<f64>() / p as f64;
    let mut ridge = 1e-12 * tr;
    for _ in 0..6 {
        let mut ar = a.clone();
        for i in 0..p {
            ar[i][i] += ridge;
        }
        if let Some(coef) = chol_solve(&ar, &b) {
            return Ok(Fitted::Poly { exps, coef });
        }
        ridge = (ridge * 100.0).max(1e-10 * tr);
    }
    Err("polynomial normal equations are singular".into())
}

fn fit_model(kind: MopModelKind, x: &[Vec<f64>], y: &[f64], seed: u64) -> Result<Fitted, String> {
    if x.is_empty() || x.len() != y.len() || x[0].is_empty() {
        return Err("empty or mismatched training data".into());
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Fitted, String> {
        match kind {
            MopModelKind::Linear => fit_poly(x, y, 1),
            MopModelKind::Quadratic => fit_poly(x, y, 2),
            MopModelKind::Cubic => fit_poly(x, y, 3),
            MopModelKind::Mls => fit_mls(x, y).map(Fitted::Mls),
            MopModelKind::Kriging => {
                if x.len() < 6 {
                    return Err("too few samples for Kriging".into());
                }
                GaussianProcess::fit(x, y, MeanKind::Ordinary, 2, seed).map(Fitted::Gp)
            }
            MopModelKind::Gp => {
                if x.len() < x[0].len() + 4 {
                    return Err("too few samples for a GP with linear trend".into());
                }
                GaussianProcess::fit(x, y, MeanKind::Universal, 2, seed).map(Fitted::Gp)
            }
            MopModelKind::Pce => {
                if x.len() < 8 {
                    return Err("too few samples for PCE".into());
                }
                Pce::fit_unit(x, y, 6, 1.0).map(Fitted::Pce)
            }
            MopModelKind::RbfTps => RbfSurrogate::fit(x, y, RbfKernel::ThinPlateSpline).map(Fitted::Rbf),
            MopModelKind::RbfGaussian => RbfSurrogate::fit(x, y, RbfKernel::Gaussian).map(Fitted::Rbf),
        }
    }));
    match res {
        Ok(r) => r,
        Err(_) => Err("meta-model fit panicked".into()),
    }
}

impl Fitted {
    fn predict(&self, x: &[f64]) -> f64 {
        match self {
            Fitted::Poly { exps, coef } => poly_basis(exps, x).iter().zip(coef.iter()).map(|(a, b)| a * b).sum(),
            Fitted::Mls(m) => mls_predict(&m.x, &m.y, m.y_mean, m.h, x, None),
            Fitted::Gp(g) => g.predict(x).0,
            Fitted::Pce(p) => p.predict(x),
            Fitted::Rbf(r) => r.predict(x),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// cross validation and tournament
// ---------------------------------------------------------------------------------------------

/// Test-index sets of `k` folds of a random permutation of `0..n`.
fn kfold_sets(n: usize, k: usize, seed: u64) -> Vec<Vec<usize>> {
    let k = k.clamp(2, n.max(2));
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    perm.shuffle(&mut rng);
    let mut folds = vec![Vec::new(); k];
    for (pos, &i) in perm.iter().enumerate() {
        folds[pos % k].push(i);
    }
    folds.retain(|f| !f.is_empty());
    folds
}

struct CvScore {
    cop: f64,
    q2: f64,
    rmse: f64,
}

/// Cross-validated score of `kind` on `(x, y)` (`None` when a fold cannot be fitted).
fn cv_score(kind: MopModelKind, x: &[Vec<f64>], y: &[f64], folds: &[Vec<usize>], seed: u64) -> Option<CvScore> {
    let n = x.len();
    let ybar = y.iter().sum::<f64>() / n as f64;
    let sst: f64 = y.iter().map(|v| (v - ybar) * (v - ybar)).sum();
    let mut sse = 0.0;
    for test in folds {
        let mut in_test = vec![false; n];
        for &i in test {
            in_test[i] = true;
        }
        let xt: Vec<Vec<f64>> = (0..n).filter(|&i| !in_test[i]).map(|i| x[i].clone()).collect();
        let yt: Vec<f64> = (0..n).filter(|&i| !in_test[i]).map(|i| y[i]).collect();
        let model = fit_model(kind, &xt, &yt, seed).ok()?;
        for &i in test {
            let r = y[i] - model.predict(&x[i]);
            if !r.is_finite() {
                return None;
            }
            sse += r * r;
        }
    }
    let q2 = if sst > 1e-300 { 1.0 - sse / sst } else { 0.0 };
    Some(CvScore { cop: q2.clamp(0.0, 1.0), q2, rmse: (sse / n as f64).sqrt() })
}

fn select_cols(x: &[Vec<f64>], cols: &[usize]) -> Vec<Vec<f64>> {
    x.iter().map(|row| cols.iter().map(|&c| row[c]).collect()).collect()
}

/// Scores every model on `x` and returns the entries best first (ties within `tie_tol` keep input order).
fn tournament(
    kinds: &[MopModelKind],
    x: &[Vec<f64>],
    y: &[f64],
    folds: &[Vec<usize>],
    seed: u64,
    tie_tol: f64,
) -> Vec<TournamentEntry> {
    let mut entries: Vec<TournamentEntry> = Vec::new();
    for &k in kinds {
        if let Some(s) = cv_score(k, x, y, folds, seed) {
            entries.push(TournamentEntry {
                model: k,
                label: k.label().to_string(),
                cop: s.cop,
                q2: s.q2,
                rmse: s.rmse,
            });
        }
    }
    // stable selection of the winner: earlier models win ties
    let mut best: Option<usize> = None;
    for (i, e) in entries.iter().enumerate() {
        if best.is_none_or(|b| e.cop > entries[b].cop + tie_tol) {
            best = Some(i);
        }
    }
    if let Some(b) = best {
        let w = entries.remove(b);
        entries.sort_by(|a, c| c.cop.total_cmp(&a.cop));
        entries.insert(0, w);
    }
    entries
}

fn best_cop(kinds: &[MopModelKind], x: &[Vec<f64>], y: &[f64], folds: &[Vec<usize>], seed: u64, tie_tol: f64) -> f64 {
    tournament(kinds, x, y, folds, seed, tie_tol).first().map(|e| e.cop).unwrap_or(0.0)
}

/// Forward input selection by CV R² gain; returns the selected columns (ascending) and their CV R².
fn forward_select(
    cand: &[usize],
    x: &[Vec<f64>],
    y: &[f64],
    set: &MopSettings,
    folds: &[Vec<usize>],
) -> (Vec<usize>, f64) {
    let mut selected: Vec<usize> = Vec::new();
    let mut cur = 0.0;
    loop {
        let rest: Vec<usize> = cand.iter().copied().filter(|c| !selected.contains(c)).collect();
        if rest.is_empty() {
            break;
        }
        let mut best_cols: Option<Vec<usize>> = None;
        let mut best_val = cur;
        for &j in &rest {
            let mut cols = selected.clone();
            cols.push(j);
            let v = best_cop(&set.selection_models, &select_cols(x, &cols), y, folds, set.seed, set.tie_tol);
            if v > best_val {
                best_val = v;
                best_cols = Some(cols);
            }
        }
        if best_cols.is_none() || best_val - cur < set.min_gain {
            // interaction effect: no single input helps, try pairs
            let mut best_pair: Option<Vec<usize>> = None;
            let mut pair_val = cur;
            for (a, &ja) in rest.iter().enumerate() {
                for &jb in rest.iter().skip(a + 1) {
                    let mut cols = selected.clone();
                    cols.push(ja);
                    cols.push(jb);
                    let v = best_cop(&set.selection_models, &select_cols(x, &cols), y, folds, set.seed, set.tie_tol);
                    if v > pair_val {
                        pair_val = v;
                        best_pair = Some(cols);
                    }
                }
            }
            if let Some(cols) = best_pair
                && pair_val - cur >= set.min_gain
            {
                selected = cols;
                cur = pair_val;
                continue;
            }
            break;
        }
        selected = best_cols.unwrap();
        cur = best_val;
    }
    selected.sort_unstable();
    (selected, cur)
}

// ---------------------------------------------------------------------------------------------
// public surrogate tournament
// ---------------------------------------------------------------------------------------------

/// Fitted surrogate tournament of one response.
pub struct Mop {
    result: MopResult,
    fitted: Fitted,
    lo: Vec<f64>,
    span: Vec<f64>,
    cols: Vec<usize>,
}

impl Mop {
    /// Runs the tournament (see the module docs). `x[i]` are physical inputs, `names` their labels.
    pub fn fit(x: &[Vec<f64>], y: &[f64], names: &[String], set: &MopSettings) -> Result<Mop, String> {
        let n = x.len();
        if n < 6 || y.len() != n {
            return Err("Surrogate tournament needs at least 6 samples with one response value each".into());
        }
        let d = x[0].len();
        if d == 0
            || x.iter().any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
            || y.iter().any(|v| !v.is_finite())
        {
            return Err("Surrogate tournament samples must be finite rows of equal length".into());
        }
        let mut warnings: Vec<String> = Vec::new();
        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        for r in x {
            for j in 0..d {
                lo[j] = lo[j].min(r[j]);
                hi[j] = hi[j].max(r[j]);
            }
        }
        let span: Vec<f64> = (0..d).map(|j| if hi[j] - lo[j] > 1e-300 { hi[j] - lo[j] } else { 1.0 }).collect();
        let varying: Vec<usize> = (0..d).filter(|&j| hi[j] - lo[j] > 1e-300).collect();
        if varying.is_empty() {
            return Err("all inputs are constant".into());
        }
        let xu: Vec<Vec<f64>> = x.iter().map(|r| (0..d).map(|j| (r[j] - lo[j]) / span[j]).collect()).collect();
        let ybar = y.iter().sum::<f64>() / n as f64;
        if y.iter().map(|v| (v - ybar) * (v - ybar)).sum::<f64>() <= 1e-300 {
            warnings.push("the response is constant: CV R² is 0".into());
        }
        let folds = kfold_sets(n, if n < set.folds.max(2) { n } else { set.folds.max(2) }, set.seed);
        let names: Vec<String> =
            (0..d).map(|j| names.get(j).cloned().unwrap_or_else(|| format!("x{}", j + 1))).collect();

        let mut cop_all = None;
        let mut cols: Vec<usize> = varying.clone();
        let mut sel_cop = 0.0;
        let do_filter = set.filter_inputs && varying.len() > 1 && varying.len() <= set.max_filter_inputs;
        if set.filter_inputs && varying.len() > set.max_filter_inputs {
            warnings.push(format!("input filtering skipped: more than {} inputs", set.max_filter_inputs));
        }
        let mut tour_all: Option<Vec<TournamentEntry>> = None;
        if do_filter {
            let (sel, v) = forward_select(&varying, &xu, y, set, &folds);
            let ta = tournament(&set.models, &select_cols(&xu, &varying), y, &folds, set.seed, set.tie_tol);
            cop_all = ta.first().map(|e| e.cop);
            if sel.is_empty() {
                warnings.push(
                    "no input improves the CV R²: the response looks like noise or needs more samples; all inputs kept"
                        .into(),
                );
            } else {
                cols = sel;
                sel_cop = v;
            }
            tour_all = Some(ta);
        }
        let xs = select_cols(&xu, &cols);
        let mut tour = tournament(&set.models, &xs, y, &folds, set.seed, set.tie_tol);
        if do_filter && cols.len() < varying.len() {
            // the filtered set must not be worse than keeping everything
            let cop_sel = tour.first().map(|e| e.cop).unwrap_or(0.0);
            if let (Some(ca), Some(ta)) = (cop_all, tour_all.take())
                && ca > cop_sel + set.min_gain
            {
                warnings.push("the all-input tournament beats the filtered one; all inputs kept".into());
                cols = varying.clone();
                tour = ta;
            }
        }
        let _ = sel_cop;
        let best = tour.first().cloned().ok_or("no meta-model could be fitted to the samples")?;
        let xs = select_cols(&xu, &cols);
        let fitted = fit_model(best.model, &xs, y, set.seed)?;

        // CV R² importance: loss of CV R² when an input is removed
        let mut importance = vec![0.0; d];
        if cols.len() > 1 {
            for (pos, &c) in cols.iter().enumerate() {
                let rest: Vec<usize> = cols.iter().enumerate().filter(|(q, _)| *q != pos).map(|(_, &v)| v).collect();
                let cop_wo =
                    cv_score(best.model, &select_cols(&xu, &rest), y, &folds, set.seed).map(|s| s.cop).unwrap_or(0.0);
                importance[c] = (best.cop - cop_wo).max(0.0);
            }
        } else if let Some(&c) = cols.first() {
            importance[c] = best.cop;
        }
        if best.cop < 0.5 {
            warnings.push(format!("CV R² = {:.2} < 0.5: the meta-model is a poor predictor (more samples or a different input set needed)", best.cop));
        }
        let result = MopResult {
            var_names: names.clone(),
            best_model: best.model,
            best_model_label: best.label.clone(),
            cop: best.cop,
            selected_inputs: cols.clone(),
            selected_names: cols.iter().map(|&c| names[c].clone()).collect(),
            cop_importance: importance,
            tournament: tour,
            cop_all_inputs: cop_all,
            n_train: n,
            folds: folds.len(),
            warnings,
        };
        Ok(Mop { result, fitted, lo, span, cols })
    }

    pub fn result(&self) -> &MopResult {
        &self.result
    }

    /// Cross-validated R² (CV R²) of the final model.
    pub fn cop(&self) -> f64 {
        self.result.cop
    }

    pub fn model_kind(&self) -> MopModelKind {
        self.result.best_model
    }

    /// Meta-model response at the physical point `x` (inputs outside the sampled range extrapolate).
    pub fn predict(&self, x: &[f64]) -> f64 {
        let u: Vec<f64> =
            self.cols.iter().map(|&c| (x.get(c).copied().unwrap_or(self.lo[c]) - self.lo[c]) / self.span[c]).collect();
        self.fitted.predict(&u)
    }
}

// ---------------------------------------------------------------------------------------------
// study glue
// ---------------------------------------------------------------------------------------------

/// Result of a surrogate tournament study over all outputs of a Monte Carlo setup.
#[derive(Clone, Debug, Serialize)]
pub struct MopStudyResult {
    pub var_names: Vec<String>,
    pub output_names: Vec<String>,
    pub n_samples: usize,
    pub n_failed: usize,
    pub outputs: Vec<MopResult>,
    pub samples_x: Vec<Vec<f64>>,
    pub samples_y: Vec<Vec<f64>>,
    pub wall_time: f64,
    pub warnings: Vec<String>,
}

/// Samples the uncertain inputs of `setup` (Sobol, through its copula), evaluates the output KPIs of
/// `setup.outputs` with the model (`n_samples` runs in parallel batches), and fits a tournament surrogate per output.
pub fn run_mop_with_setup(
    project: &Project,
    setup: &McSetup,
    set: &MopSettings,
    n_samples: usize,
    cancel: &AtomicBool,
) -> Result<MopStudyResult, String> {
    let t0 = Instant::now();
    if setup.vars.is_empty() || setup.outputs.is_empty() {
        return Err("Surrogate tournament needs uncertain variables and at least one output".into());
    }
    let (cop, warn) = GaussianCopula::new(&setup.vars, &setup.correlations)?;
    let xs = sample_correlated(&cop, McSampler::Sobol, n_samples.max(8), set.seed);
    let objs: Vec<Objective> = setup
        .outputs
        .iter()
        .map(|o| Objective {
            name: o.name.clone(),
            expr: o.expr.clone(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: o.unit.clone(),
        })
        .collect();
    let reqs: Vec<EvalRequest> = xs
        .iter()
        .enumerate()
        .map(|(k, x)| EvalRequest {
            id: k,
            overrides: uncertain_overrides(project, &setup.vars, x),
            mode: EvalMode::KpiOnly,
        })
        .collect();
    let exprs: Vec<&str> = setup.outputs.iter().map(|o| o.expr.as_str()).collect();
    let eval_opts = EvalOptions {
        selected_channels: None,
        compute_cad_kpis: crate::opt::kpi::expressions_need_cad_kpis(&exprs),
    };
    let rows: Vec<Option<Vec<f64>>> =
        run_eval_batch_map_with_options(project, &reqs, &eval_opts, cancel, None, |_, req, out| {
        if out.result.error.is_some() {
            return None;
        }
        let mut row = Vec::with_capacity(objs.len());
        for o in &objs {
            match eval_objective_raw(o, &out.result, &req.overrides) {
                Ok(v) if v.is_finite() => row.push(v),
                _ => return None,
            }
        }
        Some(row)
    });
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(STOPPED.to_string());
    }
    let mut kx: Vec<Vec<f64>> = Vec::new();
    let mut ky: Vec<Vec<f64>> = Vec::new();
    let mut failed = 0usize;
    for (x, r) in xs.iter().zip(rows.into_iter()) {
        match r {
            Some(row) => {
                kx.push(x.clone());
                ky.push(row);
            }
            None => failed += 1,
        }
    }
    let names: Vec<String> = setup.vars.iter().map(|v| v.param.clone()).collect();
    let mut outputs = Vec::with_capacity(objs.len());
    let mut warnings: Vec<String> = Vec::new();
    if let Some(w) = warn {
        warnings.push(w);
    }
    if failed > 0 {
        warnings.push(format!("{failed} of {} runs failed and were dropped", xs.len()));
    }
    for (m, o) in objs.iter().enumerate() {
        let y: Vec<f64> = ky.iter().map(|r| r[m]).collect();
        let mop = Mop::fit(&kx, &y, &names, set).map_err(|e| format!("output '{}': {e}", o.name))?;
        outputs.push(mop.result().clone());
    }
    Ok(MopStudyResult {
        var_names: names,
        output_names: objs.iter().map(|o| o.name.clone()).collect(),
        n_samples: kx.len(),
        n_failed: failed,
        outputs,
        samples_x: kx,
        samples_y: ky,
        wall_time: t0.elapsed().as_secs_f64(),
        warnings,
    })
}
