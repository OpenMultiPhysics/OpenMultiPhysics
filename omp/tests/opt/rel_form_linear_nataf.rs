//! FORM (improved HL-RF) on linear limit states against closed forms, and the Nataf correlation adjustment.
//!
//! Linear limit state `G = a . X + b` of normal inputs: `beta = mu_G / sigma_G`, `P_f = Phi(-beta)`,
//! `sigma_G^2 = a^T Sigma a` (exact for any correlation). For lognormal inputs `G = ln X1 - ln X2` is linear in the
//! latent normals of the Nataf transform, so `beta = mu_G / sigma_G` with `sigma_G^2 = s1^2 + s2^2 - 2 R12 s1 s2`
//! where `R12` is the latent (Nataf) correlation, which for two lognormals is `ln(1 + rho d1 d2) / (s1 s2)`
//! (Der Kiureghian & Liu 1986), `d_i = sqrt(exp(s_i^2) - 1)`.

use omp::opt::copula::{GaussianCopula, norm_cdf};
use omp::opt::reliability::{FormSettings, LimitState, StdNormalMap, form};
use omp::opt::schema::{CorrelationSpec, Distribution, UncertainVar};

fn var(name: &str, dist: Distribution) -> UncertainVar {
    UncertainVar { param: name.into(), unit: String::new(), dist }
}

fn corr(a: &str, b: &str, rho: f64) -> CorrelationSpec {
    CorrelationSpec { pairs: vec![(a.into(), b.into(), rho)] }
}

#[test]
fn form_linear_normal_limit_state_is_exact() {
    // resistance R ~ N(500, 50), load S ~ N(300, 60), G = R - S
    let vars = vec![
        var("R", Distribution::Normal { mean: 500.0, std: 50.0 }),
        var("S", Distribution::Normal { mean: 300.0, std: 60.0 }),
    ];
    let map = StdNormalMap::new(&vars, &CorrelationSpec::default(), true).unwrap();
    let sig_g = (50.0f64.powi(2) + 60.0f64.powi(2)).sqrt();
    let beta_exact = 200.0 / sig_g;
    for improved in [true, false] {
        let ls = LimitState::from_fn(|x| x[0] - x[1]);
        let res = form(&ls, &map, &FormSettings { improved, ..Default::default() }).unwrap();
        assert!(res.converged, "improved = {improved}: not converged ({:?})", res.warnings);
        assert!((res.beta - beta_exact).abs() < 1e-6, "beta {} vs {beta_exact}", res.beta);
        assert!(
            (res.pf - norm_cdf(-beta_exact)).abs() < 1e-8 * norm_cdf(-beta_exact).max(1e-12) + 1e-12,
            "pf {} vs {}",
            res.pf,
            norm_cdf(-beta_exact)
        );
        assert!(res.iterations <= 3, "linear limit state needs <= 3 iterations, took {}", res.iterations);
        // direction towards failure: resistance low, load high; importance factors sigma_i^2 / sigma_G^2
        assert!(
            (res.alpha[0] + 50.0 / sig_g).abs() < 1e-6 && (res.alpha[1] - 60.0 / sig_g).abs() < 1e-6,
            "alpha {:?}",
            res.alpha
        );
        assert!(
            (res.importance[0] - 2500.0 / 6100.0).abs() < 1e-6 && (res.importance[1] - 3600.0 / 6100.0).abs() < 1e-6
        );
        // design point on the limit-state surface: R* = S*
        assert!((res.x_star[0] - res.x_star[1]).abs() < 1e-5, "x* = {:?}", res.x_star);
    }
}

#[test]
fn form_correlated_normals_use_the_full_covariance() {
    let vars = vec![
        var("R", Distribution::Normal { mean: 500.0, std: 50.0 }),
        var("S", Distribution::Normal { mean: 300.0, std: 60.0 }),
    ];
    let rho = 0.4;
    let map = StdNormalMap::new(&vars, &corr("R", "S", rho), true).unwrap();
    let ls = LimitState::from_fn(|x| x[0] - x[1]);
    let res = form(&ls, &map, &FormSettings::default()).unwrap();
    let sig_g = (2500.0 + 3600.0 - 2.0 * rho * 50.0 * 60.0f64).sqrt();
    let beta_exact = 200.0 / sig_g;
    assert!(res.converged);
    assert!((res.beta - beta_exact).abs() < 1e-6, "beta {} vs {beta_exact}", res.beta);
    // a positive correlation of R and S raises the reliability of G = R - S
    assert!(beta_exact > 200.0 / (2500.0 + 3600.0f64).sqrt());
}

#[test]
fn nataf_latent_correlation_matches_closed_forms() {
    // lognormal - lognormal: R = ln(1 + rho d1 d2) / (s1 s2)
    let (s1, s2, rho) = (0.3f64, 0.5f64, 0.6f64);
    let vars = vec![
        var("a", Distribution::LogNormal { mu_ln: 1.0, sigma_ln: s1 }),
        var("b", Distribution::LogNormal { mu_ln: 2.0, sigma_ln: s2 }),
    ];
    let (cop, _) = GaussianCopula::new_nataf(&vars, &corr("a", "b", rho)).unwrap();
    let (d1, d2) = ((s1 * s1).exp_m1().sqrt(), (s2 * s2).exp_m1().sqrt());
    let exact = (1.0 + rho * d1 * d2).ln() / (s1 * s2);
    let got = cop.corr_matrix[(0, 1)];
    assert!((got - exact).abs() < 1e-6, "lognormal pair: latent R = {got}, closed form {exact}");
    assert!(got > rho, "the latent correlation of positively correlated lognormals exceeds rho");

    // normal - lognormal: R = rho * d / sqrt(ln(1 + d^2)) = rho * d / s
    let s = 0.38523f64;
    let vars = vec![
        var("n", Distribution::Normal { mean: 10.0, std: 2.0 }),
        var("l", Distribution::LogNormal { mu_ln: 0.0, sigma_ln: s }),
    ];
    let (cop, _) = GaussianCopula::new_nataf(&vars, &corr("n", "l", 0.5)).unwrap();
    let d = (s * s).exp_m1().sqrt();
    let exact = 0.5 * d / s;
    let got = cop.corr_matrix[(0, 1)];
    assert!((got - exact).abs() < 1e-5, "normal-lognormal: latent R = {got}, closed form {exact}");

    // uniform - uniform: R = 2 sin(pi rho / 6)
    let vars = vec![
        var("u", Distribution::Uniform { lo: 0.0, hi: 1.0 }),
        var("v", Distribution::Uniform { lo: 2.0, hi: 3.0 }),
    ];
    let (cop, _) = GaussianCopula::new_nataf(&vars, &corr("u", "v", 0.7)).unwrap();
    assert!((cop.corr_matrix[(0, 1)] - 2.0 * (std::f64::consts::PI * 0.7 / 6.0).sin()).abs() < 1e-12);
}

#[test]
fn form_with_nataf_correlated_lognormals_matches_the_latent_normal_solution() {
    let (m1, s1, m2, s2, rho) = (10.0f64.ln(), 0.3f64, 6.0f64.ln(), 0.5f64, 0.6f64);
    let vars = vec![
        var("X1", Distribution::LogNormal { mu_ln: m1, sigma_ln: s1 }),
        var("X2", Distribution::LogNormal { mu_ln: m2, sigma_ln: s2 }),
    ];
    let map = StdNormalMap::new(&vars, &corr("X1", "X2", rho), true).unwrap();
    let (d1, d2) = ((s1 * s1).exp_m1().sqrt(), (s2 * s2).exp_m1().sqrt());
    let r_lat = (1.0 + rho * d1 * d2).ln() / (s1 * s2);
    // G = ln X1 - ln X2 is linear in the latent normals
    let ls = LimitState::from_fn(|x| x[0].ln() - x[1].ln());
    let res = form(&ls, &map, &FormSettings::default()).unwrap();
    let sig = (s1 * s1 + s2 * s2 - 2.0 * r_lat * s1 * s2).sqrt();
    let beta_exact = (m1 - m2) / sig;
    assert!(res.converged, "{:?}", res.warnings);
    assert!((res.beta - beta_exact).abs() < 1e-6 * beta_exact, "beta {} vs {beta_exact}", res.beta);
    let pf_exact = norm_cdf(-beta_exact);
    assert!((res.pf - pf_exact).abs() < 1e-6 * pf_exact, "pf {} vs {pf_exact}", res.pf);
    // ignoring the correlation (rho = 0) changes beta noticeably: the Nataf adjustment matters
    let map0 = StdNormalMap::new(&vars, &CorrelationSpec::default(), true).unwrap();
    let res0 = form(&ls, &map0, &FormSettings::default()).unwrap();
    assert!((res0.beta - res.beta).abs() > 0.1, "beta(rho = 0) = {}, beta(rho = 0.6) = {}", res0.beta, res.beta);
}
