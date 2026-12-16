//! Random-field sampling: sample covariance converges to the KL covariance (`1 / sqrt(N)`), lognormal translation
//! reproduces the target marginal and the translated correlation `rho_H = (exp(s^2 rho_G) - 1) / (exp(s^2) - 1)` (and the Nataf calibration
//! reproduces the requested `rho_H`), and the field domain of a mesh has the element measures.

use omp::fe::{ElemShape, Mesh};
use omp::opt::random_field::{
    CovKernel, FieldDomain, FieldMarginal, KlSettings, RandomField, RandomFieldSpec, field_statistics,
    lognormal_from_mean_cov,
};

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma).powi(2);
        sbb += (b[i] - mb).powi(2);
    }
    sab / (saa * sbb).sqrt()
}

#[test]
fn sample_covariance_converges_to_the_kl_covariance() {
    let dom = FieldDomain::line(1.0, 30).unwrap();
    let mut spec = RandomFieldSpec::new(CovKernel::Exponential, 0.3, FieldMarginal::Gaussian { mean: 0.0, std: 1.0 });
    spec.kl = KlSettings { max_modes: 30, variance_fraction: 0.999, max_cells: 4000 };
    let rf = RandomField::build(&dom, &spec).unwrap();
    let m = rf.n_modes();
    // target: covariance of the truncated expansion
    let kl = rf.kl();
    let target =
        |i: usize, j: usize| -> f64 { (0..m).map(|k| kl.eigenvalues[k] * kl.modes[k][i] * kl.modes[k][j]).sum() };
    // it reproduces the kernel up to the truncated variance
    let kernel = |i: usize, j: usize| (-(dom.points[i][0] - dom.points[j][0]).abs() / 0.3).exp();
    for (i, j) in [(0, 0), (5, 5), (3, 8), (10, 25)] {
        assert!(
            (target(i, j) - kernel(i, j)).abs() < 0.02,
            "KL covariance({i},{j}) = {} vs kernel {}",
            target(i, j),
            kernel(i, j)
        );
    }
    let max_err = |n: usize| -> f64 {
        let (_, fields) = rf.sample_fields(n, 17);
        let mut worst = 0.0f64;
        for i in (0..30).step_by(3) {
            for j in (i..30).step_by(3) {
                let c: f64 = fields.iter().map(|f| f[i] * f[j]).sum::<f64>() / n as f64;
                worst = worst.max((c - target(i, j)).abs());
            }
        }
        worst
    };
    let (e_small, e_big) = (max_err(500), max_err(20_000));
    // standard error of a covariance estimate of unit-variance Gaussians: sqrt((1 + C^2) / N) <= 1.42 / sqrt(N)
    assert!(e_big < 5.0 * 1.42 / (20_000.0f64).sqrt(), "N = 20000: max covariance error {e_big}");
    assert!(e_small < 5.0 * 1.42 / (500.0f64).sqrt(), "N = 500: max covariance error {e_small}");
    assert!(e_big < e_small, "error must shrink with N: {e_small} -> {e_big}");
}

#[test]
fn lognormal_translation_marginal_and_correlation() {
    let (mean, cov, ell) = (200.0e9, 0.2, 0.4);
    let dist = lognormal_from_mean_cov(mean, cov);
    let s2 = (1.0 + cov * cov).ln();
    let dom = FieldDomain::line(1.0, 20).unwrap();
    let mut spec = RandomFieldSpec::new(CovKernel::Exponential, ell, FieldMarginal::Translated(dist.clone()));
    spec.kl = KlSettings { max_modes: 40, variance_fraction: 0.9999, max_cells: 4000 };
    let rf = RandomField::build(&dom, &spec).unwrap();
    let n = 20_000;
    let (_xi, fields) = rf.sample_fields(n, 5);
    let stats = field_statistics(&fields, &[0.05, 0.5, 0.95]).unwrap();
    for i in [0usize, 7, 19] {
        assert!((stats.mean[i] / mean - 1.0).abs() < 0.01, "cell {i}: mean {}", stats.mean[i]);
        assert!((stats.std[i] / (cov * mean) - 1.0).abs() < 0.04, "cell {i}: std {}", stats.std[i]);
    }
    // median of a lognormal: exp(mu_ln) = mean / sqrt(1 + cov^2)
    let median = mean / (1.0 + cov * cov).sqrt();
    assert!((stats.quantiles[1].1[10] / median - 1.0).abs() < 0.01, "median {} vs {median}", stats.quantiles[1].1[10]);
    assert!(stats.quantiles[0].1[10] < stats.quantiles[1].1[10] && stats.quantiles[1].1[10] < stats.quantiles[2].1[10]);
    // correlation of two cells: latent rho_G = exp(-r / l) (uncalibrated) becomes (exp(s^2 rho_G) - 1) / (exp(s^2) - 1)
    let (i, j) = (3usize, 9usize);
    let r = (dom.points[i][0] - dom.points[j][0]).abs();
    let rho_g = (-r / ell).exp();
    let rho_h = ((s2 * rho_g).exp() - 1.0) / (s2.exp() - 1.0);
    let a: Vec<f64> = fields.iter().map(|f| f[i]).collect();
    let b: Vec<f64> = fields.iter().map(|f| f[j]).collect();
    let got = pearson(&a, &b);
    assert!((got - rho_h).abs() < 0.03, "translated correlation {got} vs {rho_h} (latent {rho_g})");

    // with the Nataf calibration the kernel is the correlation of the lognormal field itself
    spec.calibrate_correlation = true;
    let rfc = RandomField::build(&dom, &spec).unwrap();
    let (_xi, fc) = rfc.sample_fields(n, 6);
    let a: Vec<f64> = fc.iter().map(|f| f[i]).collect();
    let b: Vec<f64> = fc.iter().map(|f| f[j]).collect();
    let got = pearson(&a, &b);
    assert!((got - rho_g).abs() < 0.04, "calibrated correlation {got} vs requested {rho_g}");
}

#[test]
fn field_domain_from_mesh_has_the_element_measures() {
    // 4 x 2 quadrilaterals of size 0.5 x 0.25 on a 2 x 0.5 plate
    let (nx, ny) = (4usize, 2usize);
    let mut nodes = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([i as f64 * 0.5, j as f64 * 0.25, 0.0]);
        }
    }
    let mut elems: Vec<Vec<u32>> = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let n0 = (j * (nx + 1) + i) as u32;
            elems.push(vec![n0, n0 + 1, n0 + 1 + (nx as u32 + 1), n0 + (nx as u32 + 1)]);
        }
    }
    let quad = Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
    let dom = FieldDomain::from_mesh(&quad).unwrap();
    assert_eq!(dom.n(), 8);
    assert!((dom.measure() - 1.0).abs() < 1e-12, "plate area {}", dom.measure());
    assert!(dom.weights.iter().all(|&w| (w - 0.125).abs() < 1e-12));
    assert!((dom.points[0][0] - 0.25).abs() < 1e-12 && (dom.points[0][1] - 0.125).abs() < 1e-12);

    // unit cube from 2 x 2 x 2 hexahedra (volume 1) and a 3-element line of length 0.9
    let mut hn = Vec::new();
    for k in 0..=2 {
        for j in 0..=2 {
            for i in 0..=2 {
                hn.push([i as f64 * 0.5, j as f64 * 0.5, k as f64 * 0.5]);
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (k * 9 + j * 3 + i) as u32;
    let mut he: Vec<Vec<u32>> = Vec::new();
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                he.push(vec![
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ]);
            }
        }
    }
    let hex = Mesh { nodes: hn, elems: he, shape: ElemShape::Hex8, ..Default::default() };
    let hd = FieldDomain::from_mesh(&hex).unwrap();
    assert!((hd.measure() - 1.0).abs() < 1e-12 && hd.n() == 8, "cube volume {}", hd.measure());
    let line = Mesh {
        nodes: (0..=3).map(|i| [0.3 * i as f64, 0.0, 0.0]).collect(),
        elems: (0..3).map(|i| vec![i as u32, i as u32 + 1]).collect(),
        shape: ElemShape::Seg2,
        ..Default::default()
    };
    let ld = FieldDomain::from_mesh(&line).unwrap();
    assert!((ld.measure() - 0.9).abs() < 1e-12);
}
