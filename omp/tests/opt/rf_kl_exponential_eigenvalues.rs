//! Karhunen-Loeve eigenvalues of the exponential covariance `C = exp(-|x - x'| / l)` on `[0, L]` against the analytic solution of the
//! transcendental equations (Ghanem & Spanos 1991): `lambda_n = 2 c / (omega_n^2 + c^2)` with `c = 1 / l`, `a = L / 2`, and the
//! roots of `c - omega tan(omega a) = 0` (even modes) and `omega + c tan(omega a) = 0` (odd modes).
//!
//! Midpoint Nystrom discretization error is `O(h^2)`: python gives `2.6e-4` (relative, 8 largest eigenvalues, `L = 1`, `l = 0.5`)
//! at 400 cells, `1.0e-3` at 200 and `4.2e-3` at 100. The analytic values are 0.574655, 0.195471, 0.078525, 0.039778, ...

use omp::opt::random_field::{
    CovKernel, FieldDomain, FieldMarginal, KlSettings, RandomField, RandomFieldSpec, exponential_kl_eigenvalues_1d,
};

fn field(n: usize, length: f64, ell: f64, modes: usize) -> RandomField {
    let dom = FieldDomain::line(length, n).unwrap();
    let mut spec = RandomFieldSpec::new(CovKernel::Exponential, ell, FieldMarginal::Gaussian { mean: 0.0, std: 1.0 });
    spec.kl = KlSettings { max_modes: modes, variance_fraction: 1.0, max_cells: 4000 };
    RandomField::build(&dom, &spec).unwrap()
}

#[test]
fn analytic_exponential_eigenvalues_are_the_known_values() {
    let lam = exponential_kl_eigenvalues_1d(1.0, 0.5, 1.0, 8);
    let known = [
        0.5746552163,
        0.1954706187,
        0.0785246054,
        0.0397782885,
        0.0235633386,
        0.0154657256,
        0.0108922716,
        0.0080717311,
    ];
    for (a, b) in lam.iter().zip(known.iter()) {
        assert!((a - b).abs() < 1e-8, "analytic {a} vs {b}");
    }
    // the series of eigenvalues sums to the trace sigma^2 L
    let many = exponential_kl_eigenvalues_1d(1.0, 0.5, 1.0, 2000);
    let s: f64 = many.iter().sum();
    assert!((s - 1.0).abs() < 1e-3, "sum of 2000 eigenvalues {s}");
}

#[test]
fn nystrom_kl_matches_analytic_spectrum_and_converges_quadratically() {
    let (length, ell) = (1.0, 0.5);
    let analytic = exponential_kl_eigenvalues_1d(1.0, ell, length, 8);
    let mut errs = Vec::new();
    for n in [100usize, 200, 400] {
        let rf = field(n, length, ell, 8);
        let lam = &rf.kl().eigenvalues;
        assert_eq!(lam.len(), 8);
        let err = lam.iter().zip(analytic.iter()).map(|(a, b)| (a - b).abs() / b).fold(0.0f64, f64::max);
        errs.push(err);
    }
    assert!(errs[2] < 1e-3, "400 cells: max relative eigenvalue error {}", errs[2]);
    assert!(errs[0] < 1e-2, "100 cells: {}", errs[0]);
    assert!(errs[0] > 2.5 * errs[2], "second-order convergence expected: {errs:?}");
    // eigenfunctions: orthonormal in the weighted inner product, mode 1 positive (no sign change), mode 2 antisymmetric
    let rf = field(400, length, ell, 4);
    let w = &rf.domain().weights;
    let modes = &rf.kl().modes;
    for a in 0..4 {
        for b in 0..=a {
            let ip: f64 = (0..400).map(|i| w[i] * modes[a][i] * modes[b][i]).sum();
            let want = if a == b { 1.0 } else { 0.0 };
            assert!((ip - want).abs() < 1e-9, "<phi_{a}, phi_{b}> = {ip}");
        }
    }
    assert!(modes[0].iter().all(|&v| v > 0.0));
    assert!((modes[1][10] + modes[1][389]).abs() < 1e-6, "second mode is odd about the midpoint");
    // the retained eigenvalues never exceed the trace and total variance is the domain length
    assert!((rf.kl().total_variance - length).abs() < 1e-12);
}

#[test]
fn kl_truncation_reports_the_captured_variance() {
    let dom = FieldDomain::line(1.0, 200).unwrap();
    let mut spec =
        RandomFieldSpec::new(CovKernel::SquaredExponential, 0.2, FieldMarginal::Gaussian { mean: 0.0, std: 1.0 });
    spec.kl = KlSettings { max_modes: 60, variance_fraction: 0.99, max_cells: 4000 };
    let rf = RandomField::build(&dom, &spec).unwrap();
    // a smooth kernel needs few modes
    assert!(rf.n_modes() <= 15, "squared exponential, l/L = 0.2: {} modes", rf.n_modes());
    assert!(rf.kl().variance_captured() >= 0.99);
    // Matern kernels are rougher than the squared exponential at equal l: more modes for the same variance
    spec.kernel = CovKernel::Matern32;
    let rf32 = RandomField::build(&dom, &spec).unwrap();
    spec.kernel = CovKernel::Exponential;
    let rfe = RandomField::build(&dom, &spec).unwrap();
    assert!(
        rf.n_modes() < rf32.n_modes() && rf32.n_modes() <= rfe.n_modes(),
        "{} < {} <= {}",
        rf.n_modes(),
        rf32.n_modes(),
        rfe.n_modes()
    );
}
