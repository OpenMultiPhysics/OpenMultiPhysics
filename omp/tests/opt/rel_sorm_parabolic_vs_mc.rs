//! SORM on a parabolic limit state (a classic benchmark with a curved failure surface) against a
//! numerically integrated exact reference and a crude Monte Carlo band.
//!
//! `g(x) = 3 + 0.1 (x1 - x2)^2 - (x1 + x2) / sqrt(2)`, `x1, x2 ~ N(0, 1)` independent. With
//! `u_a = (x1 + x2) / sqrt(2)`, `u_b = (x1 - x2) / sqrt(2)` the failure domain is `u_a > 3 + 0.2 u_b^2`: design point
//! `beta = 3` with the curvature `kappa = 0.4` (`g = beta - u_a + kappa u_b^2 / 2`). Exact:
//! `P_f = int phi(t) Phi(-3 - 0.2 t^2) dt = 8.7877e-4` (FORM: `Phi(-3) = 1.35e-3`).
//! Reference SORM values (python, same formulas): Breitung 9.101e-4, Hohenbichler-Rackwitz 8.876e-4, Tvedt 8.770e-4.

use omp::opt::copula::{norm_cdf, norm_pdf};
use omp::opt::reliability::{
    FormSettings, LimitState, SamplingSettings, SormSettings, StdNormalMap, crude_mc, form, sorm,
};
use omp::opt::schema::{CorrelationSpec, Distribution, UncertainVar};

fn std_normals(n: usize) -> Vec<UncertainVar> {
    (0..n)
        .map(|i| UncertainVar {
            param: format!("x{}", i + 1),
            unit: String::new(),
            dist: Distribution::Normal { mean: 0.0, std: 1.0 },
        })
        .collect()
}

fn g_par(x: &[f64]) -> f64 {
    3.0 + 0.1 * (x[0] - x[1]).powi(2) - (x[0] + x[1]) / 2.0f64.sqrt()
}

fn exact_pf() -> f64 {
    // trapezoid rule of int phi(t) Phi(-3 - 0.2 t^2) dt on [-12, 12]
    let n = 24_000;
    let h = 24.0 / n as f64;
    let mut s = 0.0;
    for i in 0..=n {
        let t = -12.0 + i as f64 * h;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        s += w * norm_pdf(t) * norm_cdf(-3.0 - 0.2 * t * t);
    }
    s * h
}

#[test]
fn sorm_formulas_agree_with_the_exact_probability_and_monte_carlo() {
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(g_par);
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    assert!(f.converged, "{:?}", f.warnings);
    assert!((f.beta - 3.0).abs() < 1e-6, "beta {}", f.beta);
    assert!((f.pf - norm_cdf(-3.0)).abs() < 1e-9);
    // design point (3/sqrt2, 3/sqrt2), equal importance
    assert!(
        (f.u_star[0] - 3.0 / 2.0f64.sqrt()).abs() < 1e-5 && (f.u_star[1] - 3.0 / 2.0f64.sqrt()).abs() < 1e-5,
        "u* = {:?}",
        f.u_star
    );
    assert!((f.importance[0] - 0.5).abs() < 1e-6);

    let s = sorm(&ls, &map, &f, &SormSettings::default()).unwrap();
    assert_eq!(s.curvatures.len(), 1);
    assert!((s.curvatures[0] - 0.4).abs() < 1e-5, "kappa = {}", s.curvatures[0]);
    let q = norm_cdf(-3.0);
    let breit = q / (1.0 + 3.0 * 0.4f64).sqrt();
    assert!((s.pf_breitung - breit).abs() < 1e-4 * breit, "Breitung {} vs {breit}", s.pf_breitung);

    let exact = exact_pf();
    assert!((exact - 8.7877e-4).abs() < 2e-8, "reference integral {exact}");
    let err = |p: f64| (p - exact).abs() / exact;
    assert!(err(s.pf_breitung) < 0.06, "Breitung rel. error {:.3}", err(s.pf_breitung));
    assert!(
        err(s.pf_hohenbichler_rackwitz) < 0.03,
        "Hohenbichler-Rackwitz rel. error {:.3}",
        err(s.pf_hohenbichler_rackwitz)
    );
    assert!(err(s.pf_tvedt) < 0.01, "Tvedt rel. error {:.4}", err(s.pf_tvedt));
    // the three-term formula is the most accurate, and every SORM variant beats FORM (rel. error 54 %)
    assert!(err(s.pf_tvedt) < err(s.pf_hohenbichler_rackwitz) && err(s.pf_hohenbichler_rackwitz) < err(s.pf_breitung));
    assert!(err(f.pf) > 0.4);

    // crude Monte Carlo with a 4 sigma band: SORM (Tvedt) lies inside
    let mc = crude_mc(&ls, &map, &SamplingSettings { n_samples: 400_000, seed: 11, ..Default::default() }).unwrap();
    let se = (exact / 400_000.0).sqrt();
    assert!((mc.pf - s.pf_tvedt).abs() < 4.0 * se, "MC {} vs Tvedt {} (se {se})", mc.pf, s.pf_tvedt);
    assert!(mc.ci95[0] < exact * 1.2 && mc.ci95[1] > exact * 0.8, "CI {:?}", mc.ci95);
    assert!(
        (mc.pf - f.pf).abs() > 4.0 * se,
        "FORM must differ from the MC probability by more than the sampling error"
    );
}

#[test]
fn analytic_gradient_gives_the_same_design_point_and_curvature() {
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(g_par).with_gradient(|x| {
        let d = 0.2 * (x[0] - x[1]);
        let c = -1.0 / 2.0f64.sqrt();
        Ok(vec![c + d, c - d])
    });
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    assert!(f.converged && (f.beta - 3.0).abs() < 1e-8, "beta {}", f.beta);
    // gradients: no finite-difference stencil, one value + one gradient call per iterate
    assert!(f.n_evals <= 4 * (f.iterations + 2), "evals {}", f.n_evals);
    let s = sorm(&ls, &map, &f, &SormSettings::default()).unwrap();
    assert!((s.curvatures[0] - 0.4).abs() < 1e-5, "kappa {}", s.curvatures[0]);
}

#[test]
fn sorm_curvature_sign_convention_concave_failure_surface() {
    // g = 3 - u_a - 0.1 u_b^2 (kappa = -0.2): the failure domain is larger than the half space, SORM > FORM
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(|x| 3.0 - x[0] - 0.1 * x[1] * x[1]);
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    let s = sorm(&ls, &map, &f, &SormSettings::default()).unwrap();
    assert!((s.curvatures[0] + 0.2).abs() < 1e-5, "kappa {}", s.curvatures[0]);
    assert!(s.pf_breitung > f.pf && s.pf_tvedt > f.pf);
}
