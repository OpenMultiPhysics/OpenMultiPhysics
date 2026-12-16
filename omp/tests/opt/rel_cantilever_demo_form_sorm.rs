//! End-to-end structural reliability on the `rel_cantilever_form_sorm` example (FE model run for every limit-state evaluation).
//!
//! Strength (constraint 0): `G = sigma_y - 0.06 F` [MPa] is linear in the normal inputs, so FORM is exact:
//! `beta = 30 / sqrt((0.06 * 112.5)^2 + 7.5^2) = 2.9732`, `Pf = Phi(-beta) = 1.474e-3`, importance `sigma_y` 0.553, `F` 0.447.
//! Serviceability (constraint 1): `delta = 4 F L^3 / (E b h^3) <= 5 mm`; FORM `beta = 2.389`, exact `Pf = 8.238e-3`
//! (numerical integration), importance `F` 0.34, `E` 0.06, `h` 0.60; SORM Tvedt within 2 % of the exact value.
//! Needs the Chrono bridge (every evaluation is a static beam run).

use crate::common::*;
use omp::opt::copula::norm_cdf;
use omp::opt::reliability::run_reliability_with_setup;
use omp::opt::schema::{ReliabilityMethod, ReliabilitySettings};
use std::sync::atomic::AtomicBool;

#[test]
fn strength_limit_state_form_is_exact_and_ispud_has_zero_variance() {
    let p = demo_id("rel_cantilever_form_sorm");
    let setup = p.mc.as_ref().expect("mc setup");
    let cancel = AtomicBool::new(false);
    let beta_exact = 30.0 / ((0.06f64 * 112.5).powi(2) + 7.5f64.powi(2)).sqrt();
    assert!((beta_exact - 2.9732).abs() < 1e-3);

    let st = ReliabilitySettings { constraint: 0, method: ReliabilityMethod::Form, ..Default::default() };
    let r = run_reliability_with_setup(&p, setup, &st, &cancel).expect("FORM");
    let form = r.form.as_ref().unwrap();
    assert!(form.converged, "FORM did not converge: {:?}", form.warnings);
    assert!((form.beta - beta_exact).abs() < 1e-4, "beta {} vs {beta_exact}", form.beta);
    assert!((form.pf / norm_cdf(-beta_exact) - 1.0).abs() < 1e-3);
    let names = &r.var_names;
    let imp = |n: &str| form.importance[names.iter().position(|v| v == n).unwrap()];
    assert!(
        (imp("sigma_y") - 0.553).abs() < 5e-3 && (imp("f_tip") - 0.447).abs() < 5e-3,
        "importance {:?}",
        form.importance
    );
    assert!(imp("e_mod") < 1e-6 && imp("h_beam") < 1e-6);

    // line sampling along alpha: every line crosses the surface at the same distance for a linear limit state
    let st =
        ReliabilitySettings { constraint: 0, method: ReliabilityMethod::Ispud, n_samples: 64, ..Default::default() };
    let r = run_reliability_with_setup(&p, setup, &st, &cancel).expect("ISPUD");
    let s = r.sampling.as_ref().unwrap();
    assert!((s.pf / norm_cdf(-beta_exact) - 1.0).abs() < 1e-3, "ISPUD pf {} vs {}", s.pf, norm_cdf(-beta_exact));
    assert!(s.std_error < 1e-3 * s.pf, "ISPUD std error {} for pf {}", s.std_error, s.pf);
}

#[test]
fn deflection_limit_state_form_and_sorm_match_the_exact_tail() {
    let p = demo_id("rel_cantilever_form_sorm");
    let setup = p.mc.as_ref().expect("mc setup");
    let cancel = AtomicBool::new(false);
    let st = ReliabilitySettings { constraint: 1, method: ReliabilityMethod::Sorm, ..Default::default() };
    let r = run_reliability_with_setup(&p, setup, &st, &cancel).expect("SORM");
    let form = r.form.as_ref().unwrap();
    assert!(form.converged, "{:?}", form.warnings);
    assert!((form.beta - 2.389).abs() < 5e-3, "FORM beta {}", form.beta);
    let imp = |n: &str| form.importance[r.var_names.iter().position(|v| v == n).unwrap()];
    assert!(
        (imp("h_beam") - 0.60).abs() < 0.03 && (imp("f_tip") - 0.34).abs() < 0.03 && (imp("e_mod") - 0.06).abs() < 0.02,
        "{:?}",
        form.importance
    );
    let sorm = r.sorm.as_ref().unwrap();
    let exact = 8.238e-3;
    assert!((sorm.pf_tvedt / exact - 1.0).abs() < 0.02, "Tvedt {} vs {exact}", sorm.pf_tvedt);
    assert!((sorm.pf_breitung / exact - 1.0).abs() < 0.06, "Breitung {} vs {exact}", sorm.pf_breitung);
    // FORM is conservative here (negative curvatures are small), SORM corrects it downwards
    assert!(form.pf > exact && sorm.pf_tvedt < form.pf);
    assert!(r.n_evals < 400, "{} model runs", r.n_evals);
}
