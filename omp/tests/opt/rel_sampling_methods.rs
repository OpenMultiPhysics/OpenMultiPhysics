//! Sampling methods of the reliability module: ISPUD line sampling (variance reduction against crude Monte Carlo),
//! design-point importance sampling, directional simulation, subset simulation, and the incomplete gamma function.
//!
//! Benchmark (see `rel_sorm_parabolic_vs_mc`): `g = 3 + 0.1 (x1 - x2)^2 - (x1 + x2) / sqrt(2)`, exact `P_f = 8.7877e-4`.
//! Along the design-point direction the failure surface is `s(z) = 3 + 0.2 z^2`, so the ISPUD estimator
//! `Phi(-s(z))` has a per-sample coefficient of variation of 0.478 (python, 4e6 samples): 2.4 % at 400 lines,
//! against 169 % for 400 crude Monte Carlo samples. Importance sampling at the design point (sigma = 1, 2000 samples) has
//! a coefficient of variation of 4.5 % (python, 200 repetitions). Directional simulation of the linear limit state
//! `3 - u_1` in three dimensions has 7.5 % at 2000 directions; subset simulation of `P_f = 1e-3` (N = 1000, p0 = 0.1)
//! scatters by about 37 % (99.5 % band 0.48 - 2.36 times `P_f`).

use crate::common::measure;
use omp::opt::copula::{erfc, norm_cdf};
use omp::opt::reliability::{
    FormSettings, LimitState, SamplingSettings, StdNormalMap, crude_mc, directional_sampling, form, gamma_q,
    importance_sampling, ispud, subset_simulation,
};
use omp::opt::schema::{CorrelationSpec, Distribution, UncertainVar};
use std::f64::consts::PI;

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

const PF_PARABOLA: f64 = 8.7877e-4;

#[test]
fn gamma_q_reproduces_chi_square_survival_functions() {
    for &x2 in &[0.5f64, 1.0, 4.0, 9.0, 25.0, 60.0] {
        // n = 1: erfc(sqrt(x/2)); n = 2: exp(-x/2); n = 3: erfc(sqrt(x/2)) + sqrt(2x/pi) exp(-x/2)
        let sf1 = erfc((0.5 * x2).sqrt());
        let sf2 = (-0.5 * x2).exp();
        let sf3 = sf1 + (2.0 * x2 / PI).sqrt() * (-0.5 * x2).exp();
        for (n, sf) in [(1.0, sf1), (2.0, sf2), (3.0, sf3)] {
            let q = gamma_q(0.5 * n, 0.5 * x2);
            assert!((q - sf).abs() < 1e-12 + 1e-10 * sf, "n = {n}, x = {x2}: Q = {q}, exact {sf}");
        }
    }
    assert_eq!(gamma_q(1.5, 0.0), 1.0);
}

#[test]
fn ispud_variance_reduction_against_crude_monte_carlo() {
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(g_par);
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    let n = 400;
    let set = SamplingSettings { n_samples: n, seed: 7, ..Default::default() };
    let r = ispud(&ls, &map, &f, &set).unwrap();
    let rel = (r.pf - PF_PARABOLA).abs() / PF_PARABOLA;
    // 400 lines at a per-line CoV of 0.478 give a 2.4 % estimator CoV: 3 sd = 7.2 %.
    measure("ispud_pf_rel", rel, 0.0);
    assert!(rel < 0.075, "ISPUD Pf = {} vs {PF_PARABOLA} (rel. error {rel:.3}, cov {:.3})", r.pf, r.cov);
    assert!(r.cov < 0.04, "ISPUD cov {}", r.cov);
    // variance of the crude estimator at the same number of samples
    let var_crude = PF_PARABOLA * (1.0 - PF_PARABOLA) / n as f64;
    let var_ispud = r.std_error * r.std_error;
    assert!(var_crude / var_ispud > 500.0, "variance reduction only {:.0}", var_crude / var_ispud);
    // crude Monte Carlo with the same budget (400 samples) is useless: ~0.35 expected failures
    let mc = crude_mc(&ls, &map, &set).unwrap();
    assert!(mc.cov == 0.0 || mc.cov > 0.4, "crude MC with 400 samples cannot resolve 9e-4, cov {}", mc.cov);
    assert_eq!(r.n_hits, n, "every line must have a limit-state crossing");
}

#[test]
fn ispud_is_exact_for_a_linear_limit_state() {
    // G = 5 + x1 - 2 x2 + 0.5 x3 - x4 - ... : beta = 5 / sqrt(1 + 4 + 0.25 + 1) in five normals incl. an inert one
    let map = StdNormalMap::new(&std_normals(5), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(|x| 5.0 - x[0] + 2.0 * x[1] - 0.5 * x[2] + x[3]);
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    let beta = 5.0 / (1.0f64 + 4.0 + 0.25 + 1.0).sqrt();
    assert!((f.beta - beta).abs() < 1e-6, "beta {}", f.beta);
    let r = ispud(&ls, &map, &f, &SamplingSettings { n_samples: 50, ..Default::default() }).unwrap();
    assert!((r.pf - norm_cdf(-beta)).abs() < 1e-8 * norm_cdf(-beta), "pf {} vs {}", r.pf, norm_cdf(-beta));
    assert!(r.cov < 1e-6, "zero variance for a linear limit state, cov {}", r.cov);
}

#[test]
fn importance_sampling_at_the_design_point_beats_crude_monte_carlo() {
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(g_par);
    let f = form(&ls, &map, &FormSettings::default()).unwrap();
    let n = 2000;
    let r =
        importance_sampling(&ls, &map, &f.u_star, &SamplingSettings { n_samples: n, seed: 5, ..Default::default() })
            .unwrap();
    let rel = (r.pf - PF_PARABOLA).abs() / PF_PARABOLA;
    measure("is_pf_rel", rel, 0.0);
    assert!(rel < 0.12, "IS Pf = {} vs {PF_PARABOLA} (rel. error {rel:.3})", r.pf);
    assert!(r.cov < 0.06, "IS cov {}", r.cov);
    let var_crude = PF_PARABOLA * (1.0 - PF_PARABOLA) / n as f64;
    assert!(
        var_crude / (r.std_error * r.std_error) > 100.0,
        "variance reduction {:.1}",
        var_crude / (r.std_error * r.std_error)
    );
}

#[test]
fn directional_simulation_linear_limit_state_in_three_dimensions() {
    let map = StdNormalMap::new(&std_normals(3), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(|x| 3.0 - x[0]);
    let r =
        directional_sampling(&ls, &map, &SamplingSettings { n_samples: 2000, seed: 3, ..Default::default() }).unwrap();
    let exact = norm_cdf(-3.0);
    let rel = (r.pf - exact).abs() / exact;
    measure("ds_pf_rel", rel, 0.0);
    assert!(rel < 0.18, "DS Pf = {} vs {exact} (rel. error {rel:.3}, cov {:.3})", r.pf, r.cov);
    assert!(r.cov < 0.10, "DS cov {}", r.cov);
    // only directions with a_1 > 3 / r_max = 0.3 cross the limit state within r_max = 10: a fraction (1 - 0.3) / 2 = 0.35
    assert!(r.n_hits > 600 && r.n_hits < 800, "directions with a crossing: {}", r.n_hits);
}

#[test]
fn subset_simulation_small_probability() {
    // linear limit state with P_f = 1e-3 (beta = 3.0902); 3 levels of N = 1000
    let beta = 3.090232306167813;
    let map = StdNormalMap::new(&std_normals(2), &CorrelationSpec::default(), true).unwrap();
    let ls = LimitState::from_fn(move |x| beta - x[0]);
    let r =
        subset_simulation(&ls, &map, &SamplingSettings { n_samples: 1000, seed: 21, ..Default::default() }).unwrap();
    measure("subset_pf_rel", r.pf / 1.0e-3 - 1.0, 0.0);
    assert!(
        (0.48e-3..=2.4e-3).contains(&r.pf),
        "subset simulation Pf = {} outside 99.5% band [0.48e-3, 2.4e-3] (exact 1e-3)",
        r.pf
    );
    assert!(r.levels.len() >= 3, "levels {:?}", r.levels);
    assert!(r.levels.windows(2).all(|w| w[1] < w[0]), "thresholds must decrease: {:?}", r.levels);
    assert!(*r.levels.last().unwrap() == 0.0);
    // far fewer evaluations than crude Monte Carlo needs for 10 % accuracy (about 1e5)
    assert!(r.n_evals < 5000, "evaluations {}", r.n_evals);
    assert!(r.cov > 0.10 && r.cov < 0.35, "estimated cov {}", r.cov);
}
