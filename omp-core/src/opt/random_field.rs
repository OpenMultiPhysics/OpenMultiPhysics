//! Spatial random fields (stochastic fields) by Karhunen-Loeve expansion on finite-element meshes.
//!
//! # Gaussian field and covariance
//!
//! A stationary Gaussian field `G(x)` with unit variance has the correlation function
//! `rho(r)` of the scaled distance `r = sqrt(sum_a ((x_a - x'_a) / l_a)^2)` (anisotropic correlation lengths `l_a`):
//!
//! | [`CovKernel`] | `rho(r)` |
//! |---|---|
//! | `Exponential` | `exp(-r)` |
//! | `SquaredExponential` | `exp(-r^2 / 2)` |
//! | `Matern32` | `(1 + sqrt(3) r) exp(-sqrt(3) r)` |
//! | `Matern52` | `(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)` |
//!
//! # Karhunen-Loeve expansion (Nystrom)
//!
//! The eigenproblem `int C(x, x') phi_k(x') dx' = lambda_k phi_k(x)` is discretized on the cells `i` of a
//! [`FieldDomain`] (mesh elements, regions or a grid) with the cell measures `w_i` as quadrature weights
//! (midpoint / centroid rule): with `W = diag(w)`, `C_ij = rho(|x_i - x_j|)`, the symmetric matrix
//! `W^{1/2} C W^{1/2}` is diagonalized (dense symmetric eigen-solver of `faer`) and
//! `phi_k = W^{-1/2} v_k` so that `sum_i w_i phi_k(i)^2 = 1`. Then
//! `G(x_i) = sum_k sqrt(lambda_k) xi_k phi_k(x_i)`, `xi_k ~ N(0, 1)` independent, truncated at the number of modes that
//! captures the requested fraction of the total variance `sum_i w_i`. Eigenfunctions are evaluated at other points
//! by the Nystrom interpolation `phi_k(x) = (1 / lambda_k) sum_j w_j C(x, x_j) phi_k(x_j)`, so very fine meshes can be
//! handled on a coarse auxiliary grid. The analytic spectrum of the exponential kernel on a line
//! ([`exponential_kl_eigenvalues_1d`], transcendental equations of Ghanem & Spanos) is provided as a reference.
//!
//! # Non-Gaussian marginals (translation fields)
//!
//! `H(x) = F^{-1}(Phi(G(x)))` has the exact marginal `F` at every point. With
//! `calibrate_correlation = true` the kernel is interpreted as the correlation of `H` and converted to the
//! latent Gaussian correlation by the Nataf relation (`rho_H = f(rho_G)` inverted on a table, see
//! [`GaussianCopula::new_nataf`]); negative eigenvalues of the converted matrix are dropped.
//!
//! # Per-case sampling
//!
//! [`RandomField::sample`] maps the mode amplitudes `xi` of one Monte Carlo case to the field value of every cell.
//! The `xi_k` can be uncertain variables of an ordinary Monte Carlo / reliability / surrogate-tournament study (a few
//! independent standard normals instead of a high-dimensional correlated field), or
//! [`RandomField::overrides`] turns a sample into per-cell case-parameter overrides (`E_1`, `E_2`, ...) of a
//! model whose regions use those parameters.
//!
//! # Post-processing
//!
//! [`field_statistics`] gives the mean, standard deviation and quantile fields of an ensemble;
//! [`response_sensitivity`] gives the squared correlation of a scalar response with every mode amplitude and the
//! pointwise correlation of the response with the field (where the response is sensitive to the local value).

use crate::fe::{ElemShape, Mesh};
use crate::opt::copula::{inv_cdf, norm_cdf, GaussianCopula};
use crate::opt::mc::{pearson_r, quantile_sorted};
use crate::opt::schema::{CorrelationSpec, Distribution, UncertainVar};
use faer::{Mat, Side};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Correlation function family of the Gaussian field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovKernel {
    Exponential,
    SquaredExponential,
    Matern32,
    Matern52,
}

impl CovKernel {
    /// Correlation `rho(r)` at the scaled distance `r >= 0`.
    pub fn corr(self, r: f64) -> f64 {
        let r = r.abs();
        match self {
            CovKernel::Exponential => (-r).exp(),
            CovKernel::SquaredExponential => (-0.5 * r * r).exp(),
            CovKernel::Matern32 => {
                let s = 3.0f64.sqrt() * r;
                (1.0 + s) * (-s).exp()
            }
            CovKernel::Matern52 => {
                let s = 5.0f64.sqrt() * r;
                (1.0 + s + s * s / 3.0) * (-s).exp()
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// domain
// ---------------------------------------------------------------------------------------------

/// Cells of the discretized field: representative points (centroids) and measures (length, area or volume).
#[derive(Clone, Debug)]
pub struct FieldDomain {
    pub points: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let x = cross3(sub3(b, a), sub3(c, a));
    0.5 * dot3(x, x).sqrt()
}
fn tet_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    (dot3(sub3(b, a), cross3(sub3(c, a), sub3(d, a))) / 6.0).abs()
}

impl FieldDomain {
    pub fn new(points: Vec<[f64; 3]>, weights: Vec<f64>) -> Result<Self, String> {
        if points.is_empty() || points.len() != weights.len() {
            return Err("field domain needs matching, non-empty points and weights".into());
        }
        if weights.iter().any(|&w| !(w > 0.0) || !w.is_finite()) {
            return Err("field domain cell measures must be positive and finite".into());
        }
        Ok(Self { points, weights })
    }

    /// `n` equal cells on the segment `[0, length]` along x.
    pub fn line(length: f64, n: usize) -> Result<Self, String> {
        if !(length > 0.0) || n == 0 {
            return Err("line domain needs a positive length and n >= 1".into());
        }
        let h = length / n as f64;
        Self::new((0..n).map(|i| [(i as f64 + 0.5) * h, 0.0, 0.0]).collect(), vec![h; n])
    }

    /// `nx * ny` equal cells on the rectangle `[0, lx] x [0, ly]` (cell index `i + nx * j`).
    pub fn grid2d(lx: f64, ly: f64, nx: usize, ny: usize) -> Result<Self, String> {
        if !(lx > 0.0) || !(ly > 0.0) || nx == 0 || ny == 0 {
            return Err("grid domain needs positive sizes and counts".into());
        }
        let (hx, hy) = (lx / nx as f64, ly / ny as f64);
        let mut points = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                points.push([(i as f64 + 0.5) * hx, (j as f64 + 0.5) * hy, 0.0]);
            }
        }
        Self::new(points, vec![hx * hy; nx * ny])
    }

    /// One cell per element of `mesh`: centroid of the corner nodes and element measure (length of segments,
    /// area of triangles / quadrilaterals, volume of tetrahedra / hexahedra; higher-order elements use their corners).
    pub fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let nc = mesh.shape.n_corners();
        let mut points = Vec::with_capacity(mesh.elems.len());
        let mut weights = Vec::with_capacity(mesh.elems.len());
        for (ei, el) in mesh.elems.iter().enumerate() {
            if el.len() < nc {
                return Err(format!("element {ei} has fewer than {nc} nodes"));
            }
            let p: Vec<[f64; 3]> = el.iter().take(nc).map(|&n| mesh.nodes[n as usize]).collect();
            let mut c = [0.0; 3];
            for q in &p {
                for a in 0..3 {
                    c[a] += q[a] / nc as f64;
                }
            }
            let w = match mesh.shape.linear() {
                ElemShape::Seg2 => dot3(sub3(p[1], p[0]), sub3(p[1], p[0])).sqrt(),
                ElemShape::Tri3 => tri_area(p[0], p[1], p[2]),
                ElemShape::Quad4 => tri_area(p[0], p[1], p[2]) + tri_area(p[0], p[2], p[3]),
                ElemShape::Tet4 => tet_volume(p[0], p[1], p[2], p[3]),
                ElemShape::Hex8 => {
                    tet_volume(p[0], p[1], p[2], p[6])
                        + tet_volume(p[0], p[2], p[3], p[6])
                        + tet_volume(p[0], p[3], p[7], p[6])
                        + tet_volume(p[0], p[7], p[4], p[6])
                        + tet_volume(p[0], p[4], p[5], p[6])
                        + tet_volume(p[0], p[5], p[1], p[6])
                }
                _ => return Err("unsupported element shape".into()),
            };
            points.push(c);
            weights.push(w);
        }
        Self::new(points, weights)
    }

    pub fn n(&self) -> usize {
        self.points.len()
    }

    /// Sum of the cell measures.
    pub fn measure(&self) -> f64 {
        self.weights.iter().sum()
    }
}

// ---------------------------------------------------------------------------------------------
// Karhunen-Loeve expansion
// ---------------------------------------------------------------------------------------------

/// Truncation and solver limits of the expansion.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct KlSettings {
    /// Maximum number of modes.
    pub max_modes: usize,
    /// Keep modes until this fraction of the total variance is captured.
    pub variance_fraction: f64,
    /// Largest dense eigenproblem (number of cells).
    pub max_cells: usize,
}

impl Default for KlSettings {
    fn default() -> Self {
        Self { max_modes: 60, variance_fraction: 0.99, max_cells: 4000 }
    }
}

/// Truncated Karhunen-Loeve expansion of a zero-mean, unit-variance Gaussian field on a [`FieldDomain`].
#[derive(Clone, Debug)]
pub struct KlExpansion {
    pub eigenvalues: Vec<f64>,
    /// `modes[k][i]`: eigenfunction `k` at cell `i` (`sum_i w_i phi_k(i)^2 = 1`).
    pub modes: Vec<Vec<f64>>,
    /// Total variance `sum_i w_i` (trace of the discretized covariance operator).
    pub total_variance: f64,
    kernel: CovKernel,
    length: [f64; 3],
    domain: FieldDomain,
    /// Table `(rho_H, rho_G)` of the correlation conversion (empty: kernel used directly).
    calib: Vec<(f64, f64)>,
}

fn scaled_distance(a: [f64; 3], b: [f64; 3], l: [f64; 3]) -> f64 {
    let mut s = 0.0;
    for k in 0..3 {
        if l[k] > 0.0 && l[k].is_finite() {
            let d = (a[k] - b[k]) / l[k];
            s += d * d;
        }
    }
    s.sqrt()
}

fn calib_lookup(table: &[(f64, f64)], rho_h: f64) -> f64 {
    if table.is_empty() {
        return rho_h;
    }
    let x = rho_h.clamp(0.0, 1.0);
    let idx = table.partition_point(|&(h, _)| h <= x);
    if idx == 0 {
        return table[0].1;
    }
    if idx >= table.len() {
        return table[table.len() - 1].1;
    }
    let (h0, g0) = table[idx - 1];
    let (h1, g1) = table[idx];
    if h1 - h0 <= 1e-300 {
        return g1;
    }
    g0 + (g1 - g0) * (x - h0) / (h1 - h0)
}

impl KlExpansion {
    /// Computes the expansion of the correlation function `kernel` with correlation lengths `length`
    /// (an entry `<= 0` ignores that axis). `calib` converts a target correlation into the latent Gaussian one.
    fn compute(
        domain: &FieldDomain,
        kernel: CovKernel,
        length: [f64; 3],
        set: &KlSettings,
        calib: Vec<(f64, f64)>,
    ) -> Result<Self, String> {
        let n = domain.n();
        if n > set.max_cells {
            return Err(format!(
                "random field on {n} cells exceeds the dense eigen-solver limit of {}; build the field on a coarser auxiliary domain and use `eval_modes_at` to interpolate",
                set.max_cells
            ));
        }
        let sw: Vec<f64> = domain.weights.iter().map(|w| w.sqrt()).collect();
        let m = Mat::<f64>::from_fn(n, n, |i, j| {
            let r = scaled_distance(domain.points[i], domain.points[j], length);
            let c = if calib.is_empty() { kernel.corr(r) } else { calib_lookup(&calib, kernel.corr(r)) };
            sw[i] * c * sw[j]
        });
        let evd = m.self_adjoint_eigen(Side::Lower).map_err(|_| "covariance eigendecomposition failed".to_string())?;
        let s = evd.S().column_vector();
        let u = evd.U();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let total: f64 = domain.weights.iter().sum();
        let mut eigenvalues = Vec::new();
        let mut modes: Vec<Vec<f64>> = Vec::new();
        let mut acc = 0.0;
        for &k in order.iter().take(set.max_modes.max(1)) {
            let lam = s[k];
            if lam <= 1e-12 * total.max(1e-300) {
                break;
            }
            let mut phi: Vec<f64> = (0..n).map(|i| u[(i, k)] / sw[i]).collect();
            let integral: f64 = phi.iter().zip(domain.weights.iter()).map(|(p, w)| p * w).sum();
            let sign = if integral.abs() > 1e-10 {
                integral.signum()
            } else {
                let imax = (0..n).max_by(|&a, &b| phi[a].abs().total_cmp(&phi[b].abs())).unwrap_or(0);
                phi[imax].signum()
            };
            if sign < 0.0 {
                for p in phi.iter_mut() {
                    *p = -*p;
                }
            }
            eigenvalues.push(lam);
            modes.push(phi);
            acc += lam;
            if acc >= set.variance_fraction * total {
                break;
            }
        }
        if eigenvalues.is_empty() {
            return Err("covariance operator has no positive eigenvalue".into());
        }
        Ok(Self { eigenvalues, modes, total_variance: total, kernel, length, domain: domain.clone(), calib })
    }

    pub fn n_modes(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Fraction of the total variance captured by the retained modes.
    pub fn variance_captured(&self) -> f64 {
        self.eigenvalues.iter().sum::<f64>() / self.total_variance
    }

    /// Covariance function `C(x, x')` of the latent Gaussian field (after the optional correlation conversion).
    pub fn covariance(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        let c = self.kernel.corr(scaled_distance(a, b, self.length));
        if self.calib.is_empty() {
            c
        } else {
            calib_lookup(&self.calib, c)
        }
    }

    /// Eigenfunctions at arbitrary points by the Nystrom interpolation formula; `result[k][p]` is mode `k` at `points[p]`.
    pub fn eval_modes_at(&self, points: &[[f64; 3]]) -> Vec<Vec<f64>> {
        let d = &self.domain;
        (0..self.n_modes())
            .map(|k| {
                points
                    .iter()
                    .map(|&x| {
                        let mut s = 0.0;
                        for j in 0..d.n() {
                            s += d.weights[j] * self.covariance(x, d.points[j]) * self.modes[k][j];
                        }
                        s / self.eigenvalues[k]
                    })
                    .collect()
            })
            .collect()
    }

    /// Gaussian field `sum_k sqrt(lambda_k) xi_k phi_k` at the cells for the mode amplitudes `xi`.
    pub fn sample_gaussian(&self, xi: &[f64]) -> Vec<f64> {
        let n = self.domain.n();
        let mut g = vec![0.0; n];
        for (k, (&lam, phi)) in self.eigenvalues.iter().zip(self.modes.iter()).enumerate() {
            let a = lam.sqrt() * xi.get(k).copied().unwrap_or(0.0);
            for i in 0..n {
                g[i] += a * phi[i];
            }
        }
        g
    }

    /// Pointwise variance of the truncated expansion `sum_k lambda_k phi_k(i)^2`.
    pub fn truncated_variance(&self) -> Vec<f64> {
        let n = self.domain.n();
        (0..n)
            .map(|i| self.eigenvalues.iter().zip(self.modes.iter()).map(|(l, p)| l * p[i] * p[i]).sum())
            .collect()
    }
}

/// Eigenvalues (descending, `m` of them) of the covariance `sigma^2 exp(-|x - x'| / ell)` on a segment of
/// length `length`: `lambda = 2 c sigma^2 / (omega^2 + c^2)`, `c = 1 / ell`, with `omega` the roots of
/// `c - omega tan(omega a) = 0` (even modes) and `omega + c tan(omega a) = 0` (odd modes), `a = length / 2`
/// (Ghanem & Spanos 1991).
pub fn exponential_kl_eigenvalues_1d(sigma: f64, ell: f64, length: f64, m: usize) -> Vec<f64> {
    let a = 0.5 * length;
    let c = 1.0 / ell;
    let bisect = |f: &dyn Fn(f64) -> f64, mut lo: f64, mut hi: f64| -> f64 {
        let mut flo = f(lo);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            let fm = f(mid);
            if (fm > 0.0) == (flo > 0.0) {
                lo = mid;
                flo = fm;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let eps = 1e-12;
    let mut lams: Vec<f64> = Vec::new();
    let n_pairs = m / 2 + 2;
    for k in 0..n_pairs {
        // even mode: omega a in (k pi, k pi + pi/2): g(w) = c - w tan(w a) goes from c > 0 to -inf
        let lo = (k as f64 * PI) / a + eps;
        let hi = ((k as f64 + 0.5) * PI) / a - eps;
        let w = bisect(&|w| c - w * (w * a).tan(), lo, hi);
        lams.push(2.0 * c * sigma * sigma / (w * w + c * c));
        // odd mode: omega a in ((k + 1/2) pi, (k + 1) pi): g(w) = w + c tan(w a) goes from -inf to w > 0
        let lo = ((k as f64 + 0.5) * PI) / a + eps;
        let hi = ((k as f64 + 1.0) * PI) / a - eps;
        let w = bisect(&|w| w + c * (w * a).tan(), lo, hi);
        lams.push(2.0 * c * sigma * sigma / (w * w + c * c));
    }
    lams.sort_by(|x, y| y.total_cmp(x));
    lams.truncate(m);
    lams
}

// ---------------------------------------------------------------------------------------------
// random field with marginal
// ---------------------------------------------------------------------------------------------

/// Marginal distribution of the field value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FieldMarginal {
    /// `mean + std * G`.
    Gaussian { mean: f64, std: f64 },
    /// Any marginal through the translation `F^{-1}(Phi(G))`.
    Translated(Distribution),
}

/// Lognormal marginal with the given mean and coefficient of variation (`sigma_ln^2 = ln(1 + cov^2)`).
pub fn lognormal_from_mean_cov(mean: f64, cov: f64) -> Distribution {
    let s2 = (1.0 + cov * cov).ln();
    Distribution::LogNormal { mu_ln: mean.ln() - 0.5 * s2, sigma_ln: s2.sqrt() }
}

/// Specification of a random field.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RandomFieldSpec {
    pub kernel: CovKernel,
    /// Correlation lengths along x, y, z (`<= 0` ignores the axis).
    pub corr_length: [f64; 3],
    pub marginal: FieldMarginal,
    /// Treat the kernel as the correlation of the non-Gaussian field and convert it to the latent Gaussian one.
    #[serde(default)]
    pub calibrate_correlation: bool,
    /// Rescale the truncated latent field to unit pointwise variance before the translation (translated marginals).
    #[serde(default = "yes")]
    pub unit_variance_correction: bool,
    #[serde(default)]
    pub kl: KlSettings,
}

fn yes() -> bool {
    true
}

impl RandomFieldSpec {
    pub fn new(kernel: CovKernel, corr_length: f64, marginal: FieldMarginal) -> Self {
        Self {
            kernel,
            corr_length: [corr_length; 3],
            marginal,
            calibrate_correlation: false,
            unit_variance_correction: true,
            kl: KlSettings::default(),
        }
    }
}

/// Latent Gaussian correlation `rho_G` that gives the correlation `rho_h` between two values of the marginal `dist`
/// (Nataf relation, `GaussianCopula::new_nataf` on a pair of identical marginals).
pub fn latent_correlation(dist: &Distribution, rho_h: f64) -> Result<f64, String> {
    let vars = vec![
        UncertainVar { param: "a".into(), unit: String::new(), dist: dist.clone() },
        UncertainVar { param: "b".into(), unit: String::new(), dist: dist.clone() },
    ];
    let spec = CorrelationSpec { pairs: vec![("a".into(), "b".into(), rho_h.clamp(-1.0, 1.0))] };
    let (cop, _) = GaussianCopula::new_nataf(&vars, &spec)?;
    Ok(cop.corr_matrix[(0, 1)])
}

/// A discretized random field ready for sampling.
#[derive(Clone, Debug)]
pub struct RandomField {
    spec: RandomFieldSpec,
    kl: KlExpansion,
    unit_scale: Vec<f64>,
    pub warnings: Vec<String>,
}

impl RandomField {
    pub fn build(domain: &FieldDomain, spec: &RandomFieldSpec) -> Result<Self, String> {
        let mut warnings = Vec::new();
        if spec.corr_length.iter().all(|&l| !(l > 0.0)) {
            return Err("at least one correlation length must be positive".into());
        }
        let mut calib: Vec<(f64, f64)> = Vec::new();
        if spec.calibrate_correlation
            && let FieldMarginal::Translated(dist) = &spec.marginal
        {
            let mut table = Vec::with_capacity(42);
            let mut ok = true;
            for k in 0..=40 {
                let h = k as f64 / 40.0;
                match latent_correlation(dist, h) {
                    Ok(g) => table.push((h, g)),
                    Err(e) => {
                        warnings.push(format!("correlation calibration skipped: {e}"));
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                // enforce monotone table with fixed end points
                table[0].1 = 0.0;
                if let Some(last) = table.last_mut() {
                    last.1 = 1.0;
                }
                for i in 1..table.len() {
                    if table[i].1 < table[i - 1].1 {
                        table[i].1 = table[i - 1].1;
                    }
                }
                calib = table;
            }
        }
        let kl = KlExpansion::compute(domain, spec.kernel, spec.corr_length, &spec.kl, calib)?;
        if kl.variance_captured() < spec.kl.variance_fraction - 1e-9 {
            warnings.push(format!(
                "{} modes capture {:.1} % of the variance (requested {:.1} %); increase max_modes",
                kl.n_modes(),
                100.0 * kl.variance_captured(),
                100.0 * spec.kl.variance_fraction
            ));
        }
        let unit_scale: Vec<f64> = if spec.unit_variance_correction && matches!(spec.marginal, FieldMarginal::Translated(_)) {
            kl.truncated_variance().iter().map(|v| 1.0 / v.max(1e-12).sqrt()).collect()
        } else {
            vec![1.0; domain.n()]
        };
        Ok(Self { spec: spec.clone(), kl, unit_scale, warnings })
    }

    pub fn kl(&self) -> &KlExpansion {
        &self.kl
    }

    pub fn n_modes(&self) -> usize {
        self.kl.n_modes()
    }

    pub fn n_cells(&self) -> usize {
        self.kl.domain.n()
    }

    pub fn domain(&self) -> &FieldDomain {
        &self.kl.domain
    }

    /// Field values at the cells for one set of mode amplitudes `xi ~ N(0, I)`, with the marginal applied.
    pub fn sample(&self, xi: &[f64]) -> Vec<f64> {
        let g = self.kl.sample_gaussian(xi);
        match &self.spec.marginal {
            FieldMarginal::Gaussian { mean, std } => g.iter().map(|v| mean + std * v).collect(),
            FieldMarginal::Translated(dist) => g
                .iter()
                .zip(self.unit_scale.iter())
                .map(|(v, s)| inv_cdf(dist, norm_cdf((v * s).clamp(-37.0, 37.0)).clamp(1e-300, 1.0 - 1e-16)))
                .collect(),
        }
    }

    /// `n` independent standard-normal mode-amplitude vectors.
    pub fn sample_xi(&self, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..n).map(|_| (0..self.n_modes()).map(|_| rng.sample::<f64, _>(StandardNormal)).collect()).collect()
    }

    /// `n` independent field realizations.
    pub fn sample_fields(&self, n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let xi = self.sample_xi(n, seed);
        let fields = xi.iter().map(|x| self.sample(x)).collect();
        (xi, fields)
    }

    /// Case-parameter overrides `prefix1, prefix2, ...` (one per cell) for the realization `xi`, to be used by a model
    /// whose regions read `E_1`, `E_2`, ... as attribute values.
    pub fn overrides(&self, prefix: &str, xi: &[f64]) -> Vec<(String, f64)> {
        self.sample(xi).into_iter().enumerate().map(|(i, v)| (format!("{prefix}{}", i + 1), v)).collect()
    }

    /// Coefficients `c[i][k] = sqrt(lambda_k) phi_k(i)` of the latent Gaussian field, so that `G_i = sum_k c[i][k] xi_k`
    /// (to write the field as an expression of the mode amplitudes in a model).
    pub fn gaussian_coefficients(&self) -> Vec<Vec<f64>> {
        let n = self.n_cells();
        (0..n)
            .map(|i| (0..self.n_modes()).map(|k| self.kl.eigenvalues[k].sqrt() * self.kl.modes[k][i]).collect())
            .collect()
    }

    /// Model expressions `mean * exp(s * (sum_k c_ik xi_k) - s^2 / 2)` of a lognormal field (mean `mean`, coefficient of variation `cov`,
    /// `s^2 = ln(1 + cov^2)`) per cell, in the case parameters `{prefix}1 ... {prefix}M` (the mode amplitudes, `N(0, 1)`), to be set as
    /// attribute values of the model parts that are the cells. Uses the latent Gaussian field directly (no unit-variance correction), so
    /// it reproduces the mean and a variance within the truncated fraction.
    pub fn lognormal_cell_expressions(&self, mean: f64, cov: f64, prefix: &str) -> Vec<String> {
        let s2 = (1.0 + cov * cov).ln();
        let s = s2.sqrt();
        self.gaussian_coefficients()
            .iter()
            .map(|c| {
                let terms: Vec<String> = c.iter().enumerate().map(|(k, ck)| format!("({:.10e})*{prefix}{}", s * ck, k + 1)).collect();
                format!("{mean:.6e}*exp({} - {:.10e})", terms.join(" + "), 0.5 * s2)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// statistics and sensitivity post-processing
// ---------------------------------------------------------------------------------------------

/// Pointwise statistics of an ensemble of field realizations.
#[derive(Clone, Debug, Serialize)]
pub struct FieldStats {
    pub n_samples: usize,
    pub mean: Vec<f64>,
    /// Unbiased sample standard deviation.
    pub std: Vec<f64>,
    /// `(probability, field)` pairs.
    pub quantiles: Vec<(f64, Vec<f64>)>,
}

/// Mean, standard-deviation and quantile fields of `fields[sample][cell]`.
pub fn field_statistics(fields: &[Vec<f64>], probs: &[f64]) -> Result<FieldStats, String> {
    let ns = fields.len();
    if ns < 2 {
        return Err("field statistics need at least 2 realizations".into());
    }
    let nc = fields[0].len();
    if fields.iter().any(|f| f.len() != nc) {
        return Err("field realizations have different lengths".into());
    }
    let mut mean = vec![0.0; nc];
    let mut std = vec![0.0; nc];
    let mut quant: Vec<Vec<f64>> = vec![vec![0.0; nc]; probs.len()];
    let mut col = vec![0.0; ns];
    for i in 0..nc {
        for (s, f) in fields.iter().enumerate() {
            col[s] = f[i];
        }
        let m = col.iter().sum::<f64>() / ns as f64;
        let v = col.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (ns as f64 - 1.0);
        mean[i] = m;
        std[i] = v.max(0.0).sqrt();
        let mut sorted = col.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        for (q, &p) in probs.iter().enumerate() {
            quant[q][i] = quantile_sorted(&sorted, p);
        }
    }
    Ok(FieldStats { n_samples: ns, mean, std, quantiles: probs.iter().copied().zip(quant).collect() })
}

/// Sensitivity of a scalar response to the random field.
#[derive(Clone, Debug, Serialize)]
pub struct FieldSensitivity {
    /// Squared correlation of the response with each mode amplitude (first-order share of the variance for a
    /// response linear in `xi`).
    pub mode_r2: Vec<f64>,
    /// Pearson correlation of the response with the field value at each cell.
    pub cell_correlation: Vec<f64>,
    /// Sum of `mode_r2` (variance explained by a linear response surface in the mode amplitudes; independent `xi`).
    pub r2_linear: f64,
}

/// Sensitivities from `xi[sample][mode]`, `fields[sample][cell]` and the responses `y[sample]`.
pub fn response_sensitivity(xi: &[Vec<f64>], fields: &[Vec<f64>], y: &[f64]) -> Result<FieldSensitivity, String> {
    let ns = y.len();
    if ns < 3 || xi.len() != ns || fields.len() != ns {
        return Err("response sensitivity needs matching samples (at least 3)".into());
    }
    let nm = xi[0].len();
    let nc = fields[0].len();
    let mut mode_r2 = Vec::with_capacity(nm);
    for k in 0..nm {
        let col: Vec<f64> = xi.iter().map(|x| x[k]).collect();
        let r = pearson_r(&col, y);
        mode_r2.push(r * r);
    }
    let mut cell_corr = Vec::with_capacity(nc);
    for i in 0..nc {
        let col: Vec<f64> = fields.iter().map(|f| f[i]).collect();
        cell_corr.push(pearson_r(&col, y));
    }
    let r2 = mode_r2.iter().sum::<f64>().min(1.0);
    Ok(FieldSensitivity { mode_r2, cell_correlation: cell_corr, r2_linear: r2 })
}
