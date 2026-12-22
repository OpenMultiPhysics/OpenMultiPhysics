//! End-to-end structural reliability on the `rel_cantilever_form_sorm` example (FE model run for every limit-state evaluation).
//!
//! Strength (constraint 0): `G = sigma_y - 6 F L / (b h^2)` [MPa] with `F ~ N(750, 112.5) N`, `sigma_y ~ N(75, 7.5) MPa`,
//! `h ~ N(50, 2.5) mm`, `b = 40 mm`, `L = 1 m`. `G` is linear in `F` and `sigma_y` but convex in `h` (1/h^2), so FORM is
//! an approximation. Independent references: two-dimensional Gauss-Hermite quadrature of `Phi((s - 75) / 7.5)` over `F`
//! and `h` (300 nodes each, `sigma_y` integrated in closed form) gives the exact `Pf = 5.6970e-3` (`beta = 2.5304`); a
//! Hasofer-Lind-Rackwitz-Fiessler iteration on the closed-form `G` gives FORM `beta = 2.542015` (`Pf = 5.5108e-3`) and the
//! importance `F` 0.3693, `sigma_y` 0.3439, `h` 0.2867, `E` 0. Line sampling along the design-point direction is unbiased
//! for this single-root limit state, so it must reproduce the exact `Pf` within its own standard error.
//! Serviceability (constraint 1): `delta = 4 F L^3 / (E b h^3) <= 5 mm`; FORM `beta = 2.389`, exact `Pf = 8.238e-3`
//! (numerical integration), importance `F` 0.34, `E` 0.06, `h` 0.60; SORM Tvedt within 2 % of the exact value.
//! Needs the Chrono bridge (every evaluation is a static beam run).

use crate::common::*;
use omp::opt::copula::norm_cdf;
use omp::opt::reliability::run_reliability_with_setup;
use omp::opt::schema::{ReliabilityMethod, ReliabilitySettings};
use std::sync::atomic::AtomicBool;

#[test]
fn strength_limit_state_form_design_point_and_ispud_tail_match_the_quadrature() {
    let p = demo_id("rel_cantilever_form_sorm");
    let setup = p.mc.as_ref().expect("mc setup");
    let cancel = AtomicBool::new(false);
    let beta_form = 2.542_015f64;
    let pf_exact = 5.6970e-3f64;

    let st = ReliabilitySettings { constraint: 0, method: ReliabilityMethod::Form, ..Default::default() };
    let r = run_reliability_with_setup(&p, setup, &st, &cancel).expect("FORM");
    let form = r.form.as_ref().unwrap();
    assert!(form.converged, "FORM did not converge: {:?}", form.warnings);
    // Tolerance: the design point is an optimum of a smooth closed-form G sampled by a 1D beam run (analytic in F and h).
    measure("strength_form_beta", form.beta, beta_form);
    assert!((form.beta - beta_form).abs() < 1e-4, "beta {} vs {beta_form}", form.beta);
    assert!((form.pf / norm_cdf(-beta_form) - 1.0).abs() < 1e-3);
    // FORM underestimates the tail of a convex-in-h limit state: 3.3 % low against the exact quadrature value.
    assert!(form.pf < pf_exact && (form.pf / pf_exact - 1.0).abs() < 0.06, "FORM pf {} vs exact {pf_exact}", form.pf);
    let names = &r.var_names;
    let imp = |n: &str| form.importance[names.iter().position(|v| v == n).unwrap()];
    assert!(
        (imp("f_tip") - 0.3693).abs() < 5e-3 && (imp("sigma_y") - 0.3439).abs() < 5e-3 && (imp("h_beam") - 0.2867).abs() < 5e-3,
        "importance {:?}",
        form.importance
    );
    assert!(imp("e_mod") < 1e-6, "E does not enter the stress: {:?}", form.importance);

    // line sampling along alpha: unbiased for a single-root limit state, so it must hit the quadrature value within its error
    let st =
        ReliabilitySettings { constraint: 0, method: ReliabilityMethod::Ispud, n_samples: 64, ..Default::default() };
    let r = run_reliability_with_setup(&p, setup, &st, &cancel).expect("ISPUD");
    let s = r.sampling.as_ref().unwrap();
    measure("strength_ispud_pf", s.pf, pf_exact);
    measure("strength_ispud_std_error", s.std_error, 0.0);
    assert!(s.std_error < 0.03 * s.pf, "ISPUD std error {} for pf {}", s.std_error, s.pf);
    assert!((s.pf - pf_exact).abs() < 4.0 * s.std_error, "ISPUD pf {} vs exact {pf_exact} (se {})", s.pf, s.std_error);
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
