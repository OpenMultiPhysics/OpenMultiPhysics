//! Monte Carlo UQ sampling, Saltelli Sobol estimator, Pearson/Spearman/PRCC sensitivities,
//! Clopper–Pearson reliability intervals, streaming `PercentileBand` envelopes, surrogate
//! wrappers, and RDO composite metrics.

use crate::opt::copula::{inv_beta_inc, norm_inv_cdf, GaussianCopula};
use crate::opt::gp::{GaussianProcess, MeanKind};
use crate::opt::pce::Pce;
use crate::opt::samplers::{random_lhs, SobolSeq};
use crate::opt::schema::{
    KpiStats, McOutputSpec, McSampler, PercentileBand, SurrogateDiagnostics, SurrogateKind,
    UncertainVar, VarSensitivity,
};
use crate::run::CaseResult;
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::f64::consts::PI;

/// Generates `n` independent uniform vectors in `(0, 1)^d` for the requested [`McSampler`].
pub fn sample_unit(sampler: McSampler, n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    if n == 0 || d == 0 {
        return Vec::new();
    }
    match sampler {
        McSampler::Plain => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            (0..n)
                .map(|_| {
                    (0..d)
                        .map(|_| rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12))
                        .collect()
                })
                .collect()
        }
        McSampler::Lhs => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            random_lhs(n, d, &mut rng)
                .into_iter()
                .map(|row| row.into_iter().map(|v| v.clamp(1e-12, 1.0 - 1e-12)).collect())
                .collect()
        }
        McSampler::Sobol => {
            let mut sb = SobolSeq::new(d, true, seed);
            sb.draw(n)
        }
    }
}

/// Generates `n` correlated physical samples through `copula`.
pub fn sample_correlated(
    copula: &GaussianCopula,
    sampler: McSampler,
    n: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let unit = sample_unit(sampler, n, copula.dim(), seed);
    unit.iter()
        .map(|u| copula.to_physical_from_unit(u))
        .collect()
}

/// Builds Saltelli `(d + 2) * nb` unit sample blocks `[A, B, AB_0, ..., AB_{d-1}]` from a
/// `2 * d`-dimensional scrambled Sobol sequence.
pub fn saltelli_unit_matrices(d: usize, nb: usize, seed: u64) -> Vec<Vec<f64>> {
    if d == 0 || nb == 0 {
        return Vec::new();
    }
    let mut sb = SobolSeq::new(2 * d, true, seed);
    let raw = sb.draw(nb);
    let mut a_mat = Vec::with_capacity(nb);
    let mut b_mat = Vec::with_capacity(nb);
    for row in raw {
        a_mat.push(row[..d].to_vec());
        b_mat.push(row[d..].to_vec());
    }
    let mut out = Vec::with_capacity((d + 2) * nb);
    out.extend(a_mat.iter().cloned());
    out.extend(b_mat.iter().cloned());
    for j in 0..d {
        for k in 0..nb {
            let mut ab = a_mat[k].clone();
            ab[j] = b_mat[k][j];
            out.push(ab);
        }
    }
    out
}

/// Computes Saltelli (2010) first-order `S_i` and Jansen (1999) total-effect `S_{Ti}` indices
/// from outputs ordered as `[y_A (nb), y_B (nb), y_AB_0 (nb), ..., y_AB_{d-1} (nb)]`.
pub fn saltelli_sobol_indices(d: usize, nb: usize, y: &[f64]) -> Vec<(f64, f64)> {
    if d == 0 || nb < 2 || y.len() < (d + 2) * nb {
        return vec![(0.0, 0.0); d];
    }
    let ya = &y[0..nb];
    let yb = &y[nb..(2 * nb)];
    let mut sum = 0.0;
    let mut count = 0usize;
    for &v in ya.iter().chain(yb.iter()) {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count < 2 {
        return vec![(0.0, 0.0); d];
    }
    let mean = sum / count as f64;
    let var = ya
        .iter()
        .chain(yb.iter())
        .filter(|v| v.is_finite())
        .map(|&v| (v - mean).powi(2))
        .sum::<f64>()
        / (count - 1) as f64;
    if var <= 1e-30 {
        return vec![(0.0, 0.0); d];
    }

    let mut out = Vec::with_capacity(d);
    for j in 0..d {
        let yab = &y[((2 + j) * nb)..((3 + j) * nb)];
        let mut s_acc = 0.0;
        let mut st_acc = 0.0;
        let mut n_valid = 0usize;
        for k in 0..nb {
            if ya[k].is_finite() && yb[k].is_finite() && yab[k].is_finite() {
                s_acc += (yb[k] - mean) * (yab[k] - ya[k]);
                let diff = ya[k] - yab[k];
                st_acc += diff * diff;
                n_valid += 1;
            }
        }
        if n_valid == 0 {
            out.push((0.0, 0.0));
        } else {
            let si = (s_acc / n_valid as f64) / var;
            let sti = (0.5 * st_acc / n_valid as f64) / var;
            out.push((si.clamp(-0.5, 1.5), sti.clamp(0.0, 1.5)));
        }
    }
    out
}

/// Pearson product-moment correlation coefficient `r`.
pub fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mx = x[..n].iter().sum::<f64>() / n as f64;
    let my = y[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let denom = (sx * sy).sqrt();
    if denom <= 1e-30 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Average fractional ranks (1-based) handling ties accurately.
fn average_ranks(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && v[idx[j]] == v[idx[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Spearman rank correlation coefficient `rho`.
pub fn spearman_rho(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let rx = average_ranks(&x[..n]);
    let ry = average_ranks(&y[..n]);
    pearson_r(&rx, &ry)
}

/// Builds the `(d + 1) x (d + 1)` rank correlation matrix once from precomputed column ranks
/// `ranked_cols[0..=d]` and returns `(spearman_rho, prcc)`.
fn spearman_and_prcc_from_ranks(
    ranked_cols: &[Vec<f64>],
    d: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    if d == 0 || n < 2 {
        return (vec![0.0; d], vec![0.0; d]);
    }
    if n < 3 {
        let sp = (0..d)
            .map(|j| pearson_r(&ranked_cols[j], &ranked_cols[d]))
            .collect();
        return (sp, vec![0.0; d]);
    }

    let m = d + 1;
    let mut corr = Mat::<f64>::zeros(m, m);
    for i in 0..m {
        corr[(i, i)] = 1.0;
        for j in 0..i {
            let r = pearson_r(&ranked_cols[i], &ranked_cols[j]);
            corr[(i, j)] = r;
            corr[(j, i)] = r;
        }
    }
    let spearman: Vec<f64> = (0..d).map(|j| corr[(j, d)]).collect();

    let mut prec_opt = None;
    for &jit in &[1e-10f64, 1e-8, 1e-5, 1e-3] {
        let mut reg = corr.clone();
        for i in 0..m {
            reg[(i, i)] += jit;
        }
        if let Ok(llt) = reg.llt(Side::Lower) {
            let eye = Mat::<f64>::from_fn(m, m, |i, j| if i == j { 1.0 } else { 0.0 });
            prec_opt = Some(llt.solve(&eye));
            break;
        }
    }
    let prcc = match prec_opt {
        Some(prec) => {
            let p_yy = prec[(d, d)];
            (0..d)
                .map(|i| {
                    let denom = (prec[(i, i)] * p_yy).max(1e-30).sqrt();
                    (-prec[(i, d)] / denom).clamp(-1.0, 1.0)
                })
                .collect()
        }
        None => vec![0.0; d],
    };
    (spearman, prcc)
}

/// Partial Rank Correlation Coefficients (`PRCC`) for columns `x_cols[0..d]` against `y`,
/// via inverting the `(d+1) x (d+1)` rank correlation matrix using `faer` Cholesky.
pub fn prcc_all(samples_x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let n = samples_x.len().min(y.len());
    if n < 3 || samples_x.is_empty() {
        return Vec::new();
    }
    let d = samples_x[0].len();
    if d == 0 {
        return Vec::new();
    }
    let mut ranked_cols: Vec<Vec<f64>> = (0..d)
        .map(|j| {
            let col: Vec<f64> = samples_x[..n].iter().map(|r| r[j]).collect();
            average_ranks(&col)
        })
        .collect();
    ranked_cols.push(average_ranks(&y[..n]));
    spearman_and_prcc_from_ranks(&ranked_cols, d, n).1
}

/// Linear Type-7 quantile on a sorted slice (`p in [0, 1]`).
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Builds a Freedman–Diaconis / Sturges histogram (`edges.len() == counts.len() + 1`).
pub fn build_histogram(sorted: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = sorted.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let vmin = sorted[0];
    let vmax = sorted[n - 1];
    if (vmax - vmin).abs() <= 1e-15 {
        return (vec![vmin - 0.5, vmax + 0.5], vec![n]);
    }
    let q25 = quantile_sorted(sorted, 0.25);
    let q75 = quantile_sorted(sorted, 0.75);
    let iqr = q75 - q25;
    let sturges = (1.0 + (n as f64).log2()).ceil() as usize;
    let mut bins = if iqr > 1e-14 {
        let h = 2.0 * iqr * (n as f64).powf(-1.0 / 3.0);
        if h > 0.0 {
            ((vmax - vmin) / h).ceil() as usize
        } else {
            sturges
        }
    } else {
        sturges
    };
    bins = bins.clamp(5, 48);

    let width = (vmax - vmin) / bins as f64;
    let mut edges = Vec::with_capacity(bins + 1);
    for i in 0..=bins {
        edges.push(vmin + (i as f64) * width);
    }
    edges[bins] = vmax;

    let mut counts = vec![0usize; bins];
    for &v in sorted {
        let b = (((v - vmin) / width).floor() as usize).min(bins - 1);
        counts[b] += 1;
    }
    (edges, counts)
}

/// Computes summary statistics, process performance (`Pp`, `Ppk`, stored in `KpiStats::cp` /
/// `KpiStats::cpk` from overall sample `std`), histogram, and sensitivities for one Monte Carlo
/// output KPI.
pub fn compute_kpi_stats(
    spec: &McOutputSpec,
    samples_x: &[Vec<f64>],
    y: &[f64],
    var_names: &[String],
    sobol: Option<&[(f64, f64)]>,
) -> KpiStats {
    let paired: Vec<(&[f64], f64)> = samples_x
        .iter()
        .zip(y.iter())
        .filter(|(_, val)| val.is_finite())
        .map(|(x, &val)| (x.as_slice(), val))
        .collect();
    let n = paired.len();
    if n == 0 {
        return KpiStats {
            name: spec.name.clone(),
            unit: spec.unit.clone(),
            lsl: spec.lsl,
            usl: spec.usl,
            ..Default::default()
        };
    }

    let valid_y: Vec<f64> = paired.iter().map(|(_, v)| *v).collect();
    let mean = valid_y.iter().sum::<f64>() / n as f64;

    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &v in &valid_y {
        let d = v - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = if n > 1 { m2 / (n - 1) as f64 } else { 0.0 };
    let std = var.sqrt();
    let pop_std = (m2 / n as f64).sqrt();
    let skewness = if n >= 3 && pop_std > 1e-15 {
        let g1 = (m3 / n as f64) / pop_std.powi(3);
        let nf = n as f64;
        (nf * (nf - 1.0)).sqrt() / (nf - 2.0) * g1
    } else {
        0.0
    };
    let excess_kurtosis = if n >= 4 && pop_std > 1e-15 {
        let m2p = m2 / n as f64;
        let m4p = m4 / n as f64;
        let nf = n as f64;
        ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * (m4p / (m2p * m2p) - 3.0) + 6.0)
    } else {
        0.0
    };

    let mut sorted = valid_y.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min = sorted[0];
    let max = sorted[n - 1];
    let p1 = quantile_sorted(&sorted, 0.01);
    let p5 = quantile_sorted(&sorted, 0.05);
    let p25 = quantile_sorted(&sorted, 0.25);
    let p50 = quantile_sorted(&sorted, 0.50);
    let p75 = quantile_sorted(&sorted, 0.75);
    let p95 = quantile_sorted(&sorted, 0.95);
    let p99 = quantile_sorted(&sorted, 0.99);

    let cp = match (spec.lsl, spec.usl) {
        (Some(lsl), Some(usl)) if std > 1e-15 => Some((usl - lsl) / (6.0 * std)),
        _ => None,
    };
    let cpk = if std > 1e-15 {
        match (spec.lsl, spec.usl) {
            (Some(lsl), Some(usl)) => Some(((usl - mean) / (3.0 * std)).min((mean - lsl) / (3.0 * std))),
            (Some(lsl), None) => Some((mean - lsl) / (3.0 * std)),
            (None, Some(usl)) => Some((usl - mean) / (3.0 * std)),
            (None, None) => None,
        }
    } else {
        None
    };

    let (hist_edges, hist_counts) = build_histogram(&sorted);
    let d = var_names.len();
    let sensitivities = if d == 0 {
        Vec::new()
    } else {
        let mut col_buf = vec![0.0; n];
        let mut pearson_vals = Vec::with_capacity(d);
        let mut ranked_cols = Vec::with_capacity(d + 1);
        for j in 0..d {
            for (i, &(x, _)) in paired.iter().enumerate() {
                col_buf[i] = x.get(j).copied().unwrap_or(0.0);
            }
            pearson_vals.push(pearson_r(&col_buf, &valid_y));
            ranked_cols.push(average_ranks(&col_buf));
        }
        ranked_cols.push(average_ranks(&valid_y));
        let (spearman_vals, prccs) = spearman_and_prcc_from_ranks(&ranked_cols, d, n);
        var_names
            .iter()
            .enumerate()
            .map(|(j, name)| {
                let (s1, st) = sobol.and_then(|s| s.get(j).copied()).unwrap_or((0.0, 0.0));
                VarSensitivity {
                    var_name: name.clone(),
                    sobol_first: s1,
                    sobol_total: st,
                    pearson_r: pearson_vals[j],
                    spearman_rho: spearman_vals[j],
                    prcc: prccs[j],
                }
            })
            .collect()
    };

    KpiStats {
        name: spec.name.clone(),
        unit: spec.unit.clone(),
        n,
        mean,
        std,
        skewness,
        excess_kurtosis,
        min,
        max,
        p1,
        p5,
        p25,
        p50,
        p75,
        p95,
        p99,
        lsl: spec.lsl,
        usl: spec.usl,
        cp,
        cpk,
        hist_edges,
        hist_counts,
        sensitivities,
    }
}

/// Computes failure probability `P_f`, exact Clopper–Pearson 95% confidence interval, and
/// generalized reliability index `beta = -Phi^{-1}(P_f)` (using a `0.5 / (N + 1)` continuity
/// correction at `P_f = 0` or `1 - 0.5 / (N + 1)` at `P_f = 1` so `beta` remains finite).
pub fn reliability_stats(n_fail: usize, n_total: usize) -> (f64, [f64; 2], f64) {
    if n_total == 0 {
        return (0.0, [0.0, 1.0], 0.0);
    }
    let kf = n_fail as f64;
    let nf = n_total as f64;
    let pf = (kf / nf).clamp(0.0, 1.0);
    let ci_lo = if n_fail == 0 {
        0.0
    } else {
        inv_beta_inc(kf, nf - kf + 1.0, 0.025)
    };
    let ci_hi = if n_fail >= n_total {
        1.0
    } else {
        inv_beta_inc(kf + 1.0, nf - kf, 0.975)
    };
    let beta = if pf <= 0.0 {
        -norm_inv_cdf(0.5 / (nf + 1.0))
    } else if pf >= 1.0 {
        -norm_inv_cdf(1.0 - 0.5 / (nf + 1.0))
    } else {
        -norm_inv_cdf(pf)
    };
    (pf, [ci_lo, ci_hi], beta)
}

/// RDO composite objective `mu + sigma_weight * std`.
pub fn rdo_score(samples: &[f64], sigma_weight: f64) -> f64 {
    let valid: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    let n = valid.len();
    if n == 0 {
        return f64::INFINITY;
    }
    let mean = valid.iter().sum::<f64>() / n as f64;
    if n == 1 || sigma_weight == 0.0 {
        return mean;
    }
    let var = valid.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    mean + sigma_weight * var.sqrt()
}

/// Conditional Value-at-Risk (upper tail average above quantile `alpha`, e.g. `alpha = 0.95`).
pub fn cvar(samples: &[f64], alpha: f64) -> f64 {
    let mut valid: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if valid.is_empty() {
        return f64::INFINITY;
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    let start = ((alpha.clamp(0.0, 0.9999) * valid.len() as f64).floor() as usize)
        .min(valid.len() - 1);
    let tail = &valid[start..];
    tail.iter().sum::<f64>() / tail.len() as f64
}

const MAX_BAND_GRID: usize = 512;
const EXACT_BAND_CAP: usize = 512;
const TDIGEST_DELTA: f64 = 100.0;
const TDIGEST_BUFFER_CAP: usize = 256;

#[derive(Clone, Debug)]
struct TDigest {
    delta: f64,
    centroids: Vec<(f64, f64)>,
    buffer: Vec<f64>,
    total_weight: f64,
    min_val: f64,
    max_val: f64,
}

impl TDigest {
    fn from_exact(samples: &[f64], extra: f64) -> Self {
        let mut td = Self {
            delta: TDIGEST_DELTA,
            centroids: Vec::with_capacity(128),
            buffer: Vec::with_capacity(TDIGEST_BUFFER_CAP),
            total_weight: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        };
        for &v in samples {
            td.min_val = td.min_val.min(v);
            td.max_val = td.max_val.max(v);
            td.centroids.push((v, 1.0));
            td.total_weight += 1.0;
        }
        td.min_val = td.min_val.min(extra);
        td.max_val = td.max_val.max(extra);
        td.buffer.push(extra);
        td.total_weight += 1.0;
        td.compress();
        td
    }

    #[inline]
    fn k(&self, q: f64) -> f64 {
        (self.delta / (2.0 * PI)) * (2.0 * q - 1.0).clamp(-1.0, 1.0).asin()
    }

    fn push(&mut self, x: f64) {
        self.min_val = self.min_val.min(x);
        self.max_val = self.max_val.max(x);
        self.total_weight += 1.0;
        self.buffer.push(x);
        if self.buffer.len() >= TDIGEST_BUFFER_CAP {
            self.compress();
        }
    }

    fn compress(&mut self) {
        if self.buffer.is_empty() && self.centroids.len() <= 1 {
            return;
        }
        let mut items = std::mem::take(&mut self.centroids);
        items.extend(self.buffer.drain(..).map(|v| (v, 1.0)));
        if items.is_empty() {
            return;
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));

        let n_tot = self.total_weight.max(1.0);
        let mut merged = Vec::with_capacity(128);
        let (mut cur_mean, mut cur_w) = items[0];
        let mut weight_so_far = 0.0;
        for &(m, w) in &items[1..] {
            let q0 = (weight_so_far / n_tot).clamp(0.0, 1.0);
            let q1 = ((weight_so_far + cur_w + w) / n_tot).clamp(0.0, 1.0);
            if self.k(q1) - self.k(q0) <= 1.0 {
                let new_w = cur_w + w;
                cur_mean += (m - cur_mean) * (w / new_w);
                cur_w = new_w;
            } else {
                merged.push((cur_mean, cur_w));
                weight_so_far += cur_w;
                cur_mean = m;
                cur_w = w;
            }
        }
        merged.push((cur_mean, cur_w));
        self.centroids = merged;
    }

    fn quantile(&mut self, q: f64) -> f64 {
        self.compress();
        let m = self.centroids.len();
        if m == 0 {
            return 0.0;
        }
        if m == 1 {
            return self.centroids[0].0;
        }
        let n = self.total_weight;
        let index = q.clamp(0.0, 1.0) * n;
        let (m0, w0) = self.centroids[0];
        if index <= 0.5 * w0 {
            if w0 <= 1.0 {
                return self.min_val;
            }
            return self.min_val + (m0 - self.min_val) * (index / (0.5 * w0));
        }
        let (mlast, wlast) = self.centroids[m - 1];
        if index >= n - 0.5 * wlast {
            if wlast <= 1.0 {
                return self.max_val;
            }
            return mlast
                + (self.max_val - mlast) * ((index - (n - 0.5 * wlast)) / (0.5 * wlast));
        }
        let mut weight_so_far = 0.0;
        for i in 0..(m - 1) {
            let (mi, wi) = self.centroids[i];
            let (mj, wj) = self.centroids[i + 1];
            let ci = weight_so_far + 0.5 * wi;
            let cj = weight_so_far + wi + 0.5 * wj;
            if index <= cj {
                let denom = (cj - ci).max(1e-15);
                let t = ((index - ci) / denom).clamp(0.0, 1.0);
                return mi + t * (mj - mi);
            }
            weight_so_far += wi;
        }
        mlast
    }
}

#[derive(Clone, Debug)]
enum QuantileSketch {
    Exact(Vec<f64>),
    Digest(TDigest),
}

impl QuantileSketch {
    fn new() -> Self {
        Self::Exact(Vec::new())
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Exact(v) => v.is_empty(),
            Self::Digest(td) => td.total_weight <= 0.0,
        }
    }

    fn push(&mut self, x: f64) {
        match self {
            Self::Exact(buf) => {
                if buf.len() < EXACT_BAND_CAP {
                    buf.push(x);
                } else {
                    let td = TDigest::from_exact(buf, x);
                    *self = Self::Digest(td);
                }
            }
            Self::Digest(td) => td.push(x),
        }
    }

    fn quantiles(&mut self, ps: &[f64; 5]) -> [f64; 5] {
        match self {
            Self::Exact(buf) => {
                if buf.is_empty() {
                    return [0.0; 5];
                }
                buf.sort_by(|a, b| a.total_cmp(b));
                [
                    quantile_sorted(buf, ps[0]),
                    quantile_sorted(buf, ps[1]),
                    quantile_sorted(buf, ps[2]),
                    quantile_sorted(buf, ps[3]),
                    quantile_sorted(buf, ps[4]),
                ]
            }
            Self::Digest(td) => [
                td.quantile(ps[0]),
                td.quantile(ps[1]),
                td.quantile(ps[2]),
                td.quantile(ps[3]),
                td.quantile(ps[4]),
            ],
        }
    }
}

/// Bounded-memory streaming percentile-band envelope accumulator for tracked time-series or
/// spectrum channels.
///
/// Caps the interpolation grid at 512 points (preserving endpoints when downsampling) and tracks
/// exact sorted quantiles per grid point up to 512 samples before transitioning to a 1D merging
/// t-digest (`delta = 100.0`, ~100 centroids + 256-sample staging buffer).
#[derive(Clone, Debug)]
pub struct PercentileBandAccumulator {
    query: String,
    unit: String,
    grid: Vec<f64>,
    columns: Vec<QuantileSketch>,
}

impl PercentileBandAccumulator {
    pub fn new(query: String) -> Self {
        Self {
            query,
            unit: String::new(),
            grid: Vec::new(),
            columns: Vec::new(),
        }
    }

    pub fn push(&mut self, res: &CaseResult) {
        if let Some((grid_src, unit, vals)) = find_series(res, &self.query) {
            let n_src = grid_src.len().min(vals.len());
            if n_src == 0 {
                return;
            }
            if self.grid.is_empty() {
                self.unit = unit;
                if n_src <= MAX_BAND_GRID {
                    self.grid = grid_src[..n_src].to_vec();
                    self.columns = (0..n_src)
                        .map(|i| {
                            let mut s = QuantileSketch::new();
                            if vals[i].is_finite() {
                                s.push(vals[i]);
                            }
                            s
                        })
                        .collect();
                } else {
                    self.grid = Vec::with_capacity(MAX_BAND_GRID);
                    self.columns = Vec::with_capacity(MAX_BAND_GRID);
                    for k in 0..MAX_BAND_GRID {
                        let idx = (k * (n_src - 1) + (MAX_BAND_GRID - 1) / 2) / (MAX_BAND_GRID - 1);
                        self.grid.push(grid_src[idx]);
                        let mut s = QuantileSketch::new();
                        if vals[idx].is_finite() {
                            s.push(vals[idx]);
                        }
                        self.columns.push(s);
                    }
                }
            } else {
                for (i, &g) in self.grid.iter().enumerate() {
                    let interp = interp_series(grid_src, vals, g);
                    if interp.is_finite() {
                        self.columns[i].push(interp);
                    }
                }
            }
        }
    }

    pub fn finish(self) -> Option<PercentileBand> {
        if self.grid.is_empty() || self.columns.iter().all(|c| c.is_empty()) {
            return None;
        }
        let m = self.grid.len();
        let mut p5 = vec![0.0; m];
        let mut p25 = vec![0.0; m];
        let mut p50 = vec![0.0; m];
        let mut p75 = vec![0.0; m];
        let mut p95 = vec![0.0; m];
        let qs = [0.05, 0.25, 0.50, 0.75, 0.95];
        for (i, mut col) in self.columns.into_iter().enumerate() {
            if col.is_empty() {
                continue;
            }
            let vals = col.quantiles(&qs);
            p5[i] = vals[0];
            p25[i] = vals[1];
            p50[i] = vals[2];
            p75[i] = vals[3];
            p95[i] = vals[4];
        }
        Some(PercentileBand {
            channel: self.query,
            unit: self.unit,
            grid: self.grid,
            p5,
            p25,
            p50,
            p75,
            p95,
        })
    }
}

fn find_series<'a>(res: &'a CaseResult, query: &str) -> Option<(&'a [f64], String, &'a [f64])> {
    let q = query.trim();
    // Match time-series channels first
    for (idx, ch) in res.channels.iter().enumerate() {
        let dot = format!("{}.{}", ch.comp, ch.name);
        let slash = format!("{} / {}", ch.comp, ch.name);
        if dot.eq_ignore_ascii_case(q)
            || slash.eq_ignore_ascii_case(q)
            || ch.name.eq_ignore_ascii_case(q)
        {
            if let Some(data) = res.data.get(idx) {
                let n = res.time.len().min(data.len());
                return Some((&res.time[..n], ch.unit.clone(), &data[..n]));
            }
        }
    }
    // Fall back to frequency spectra
    for sp in &res.spectra {
        let dot = format!("{}.{}", sp.comp, sp.name);
        let slash = format!("{} / {}", sp.comp, sp.name);
        if dot.eq_ignore_ascii_case(q)
            || slash.eq_ignore_ascii_case(q)
            || sp.name.eq_ignore_ascii_case(q)
        {
            let n = sp.freq.len().min(sp.data.len());
            return Some((&sp.freq[..n], sp.unit.clone(), &sp.data[..n]));
        }
    }
    None
}

fn interp_series(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return f64::NAN;
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let hi = xs[..n].partition_point(|&v| v < x);
    if hi == 0 {
        return ys[0];
    }
    let x0 = xs[hi - 1];
    let x1 = xs[hi];
    let y0 = ys[hi - 1];
    let y1 = ys[hi];
    let dx = x1 - x0;
    if dx <= 0.0 {
        y0
    } else {
        y0 + (y1 - y0) * ((x - x0) / dx)
    }
}

/// Unified surrogate wrapper for surrogate-accelerated Monte Carlo UQ.
#[derive(Clone, Debug)]
pub enum McSurrogate {
    Pce(Pce),
    Gp {
        gp: GaussianProcess,
        lo: Vec<f64>,
        hi: Vec<f64>,
    },
    Unified {
        model: crate::opt::surrogate::SurrogateModel,
        lo: Vec<f64>,
        hi: Vec<f64>,
    },
}

fn fit_norm_bounds(x_phys: &[Vec<f64>], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut lo = vec![f64::INFINITY; d];
    let mut hi = vec![f64::NEG_INFINITY; d];
    for row in x_phys {
        for j in 0..d {
            lo[j] = lo[j].min(row[j]);
            hi[j] = hi[j].max(row[j]);
        }
    }
    for j in 0..d {
        if (hi[j] - lo[j]).abs() < 1e-12 {
            hi[j] = lo[j] + 1.0;
        }
    }
    (lo, hi)
}

impl McSurrogate {
    pub fn fit(
        kind: SurrogateKind,
        x_phys: &[Vec<f64>],
        y: &[f64],
        vars: &[UncertainVar],
        copula: &GaussianCopula,
        pce_degree: usize,
        seed: u64,
        output_name: &str,
    ) -> Result<(Self, SurrogateDiagnostics), String> {
        match kind {
            SurrogateKind::Pce => {
                let pce = Pce::fit(x_phys, y, Some(vars), Some(copula), pce_degree, 1.0)?;
                let diag = pce.loo_diagnostics(output_name);
                Ok((Self::Pce(pce), diag))
            }
            SurrogateKind::ExternalOnnx => Err(
                "SurrogateKind::ExternalOnnx is not supported for Monte Carlo surrogates (no ONNX runtime); use Pce, GpMatern52, Rbf, or MlpPinn"
                    .to_string(),
            ),
            SurrogateKind::GpMatern52 => {
                let d = vars.len();
                let (lo, hi) = fit_norm_bounds(x_phys, d);
                let x_norm: Vec<Vec<f64>> = x_phys
                    .iter()
                    .map(|row| (0..d).map(|j| (row[j] - lo[j]) / (hi[j] - lo[j])).collect())
                    .collect();
                let gp = GaussianProcess::fit(&x_norm, y, MeanKind::Universal, 4, seed)?;
                let diag = gp.loo_diagnostics(output_name);
                Ok((Self::Gp { gp, lo, hi }, diag))
            }
            SurrogateKind::Rbf | SurrogateKind::MlpPinn => {
                let d = vars.len();
                let (lo, hi) = fit_norm_bounds(x_phys, d);
                let x_norm: Vec<Vec<f64>> = x_phys
                    .iter()
                    .map(|row| (0..d).map(|j| (row[j] - lo[j]) / (hi[j] - lo[j])).collect())
                    .collect();
                let cfg = crate::opt::schema::SurrogateConfig {
                    kind,
                    ..Default::default()
                };
                let model = crate::opt::surrogate::SurrogateModel::fit_unit(
                    kind, &x_norm, y, &cfg, seed,
                )?;
                let diag = model.diagnostics(output_name);
                Ok((Self::Unified { model, lo, hi }, diag))
            }
        }
    }

    pub fn predict(&self, x_phys: &[f64]) -> f64 {
        match self {
            Self::Pce(pce) => pce.predict(x_phys),
            Self::Gp { gp, lo, hi } => {
                let x_norm: Vec<f64> = (0..gp.dim)
                    .map(|j| (x_phys[j] - lo[j]) / (hi[j] - lo[j]))
                    .collect();
                gp.predict(&x_norm).0
            }
            Self::Unified { model, lo, hi } => {
                let x_norm: Vec<f64> = (0..lo.len())
                    .map(|j| (x_phys[j] - lo[j]) / (hi[j] - lo[j]))
                    .collect();
                model.predict(&x_norm).0
            }
        }
    }
}
