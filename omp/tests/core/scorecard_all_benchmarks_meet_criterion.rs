//! Built-in verification scorecard: every benchmark of every domain meets its own tolerance.
//!
//! The scorecard is the verification summary users see, so all of its benchmarks are run, not only the electrical
//! subset. Each benchmark compares one simulated quantity with a closed-form, equilibrium or conservation reference
//! and carries a relative-error tolerance `tol_pct`. This test asserts, for the whole table:
//!
//! 1. no benchmark is missing from a run (the report holds one outcome per specification, in order) and every
//!    domain of the table is covered;
//! 2. every outcome meets its criterion: status `Pass` and `rel_error_pct <= tol_pct`. Benchmarks that need Cantera
//!    are skipped only when Cantera is not linked, and then only when `OMP_REQUIRE_CANTERA` is not set (the switch
//!    turns the skip into a failure, like the gas tests);
//! 3. the tolerances are not widened: each `tol_pct` stays at or below the ceiling frozen here (the values of the
//!    table when this test was written, set by what each benchmark resolves: closed forms at round-off level,
//!    one-step linearization or mesh error at 0.1 to 2.5 %). Loosening a tolerance to make a benchmark pass has to
//!    change this test as well;
//! 4. the reference value of nine benchmarks equals an independent closed form written out below, so a wrong
//!    reference in the table is caught as well:
//!    * RC step at t = tau: V (1 - e^-1) = 5 (1 - e^-1) = 3.1606028 V;
//!    * series RLC at resonance: |Z(f0)| = R = 10 ohm;
//!    * expansion-chamber muffler, area ratio m = (0.12 / 0.04)^2 = 9: TL = 10 log10(1 + (m - 1/m)^2 / 4) = 13.1708 dB;
//!    * leapfrog oscillator period 2 pi sqrt(m / k) = 2 pi sqrt(1 / 100) = 0.6283185 s;
//!    * damped spring-mass period 2 pi / (sqrt(k/m) sqrt(1 - zeta^2)), k = 2000 N/m, m = 10 kg, c = 20 N s/m:
//!      zeta = c / (2 sqrt(k m)) = 0.070711, T_d = 0.445403 s;
//!    * clamped-bore resultant of the bracket load (-500, 0, 2000) N: sqrt(500^2 + 2000^2) = 2061.5528 N;
//!    * steady slab conduction T_hot = 400 K;
//!    * 1 kHz, 60 dB tone: 4 sone (the definition of the sone scale: 40 phon is 1 sone, doubling per 10 phon);
//!    * stress linearization of sigma(xi) = 100 + 200 xi + 50 (xi^2 - 1/3) MPa through the thickness (xi in [-1, 1]):
//!      the bending part is the coefficient of the linear term, 200 MPa;
//! 5. each benchmark finishes inside its 5-minute bound (the wall time of every benchmark is printed with the
//!    outcome: the whole table takes a few seconds in release mode).

use crate::common::*;
use omp::scorecard::{BenchStatus, ScorecardOptions, benchmarks, run_scorecard};
use std::collections::BTreeSet;
use std::f64::consts::PI;

/// Ceiling of `tol_pct` per benchmark id [%]: round-off level for closed forms, 0.1-2.5 % where the benchmark
/// resolves a discretization (time step, mesh, chart / table accuracy of a material model or a loudness table).
const TOL_CEILING_PCT: &[(&str, f64)] = &[
    ("fea_csg_bracket_eq", 1e-4),
    ("fea_timoshenko_tip", 1.0),
    ("modal_cantilever_f1", 1.0),
    ("mbs_spring_mass_period", 0.5),
    ("circuit_rc_step_tau", 0.5),
    ("circuit_rlc_ac_zmin", 0.1),
    ("mag_ccore_saturation", 0.5),
    ("mag_helmholtz_3d_bz", 1.0),
    ("thermal_1d_conduction", 1e-4),
    ("gas_muffler_peak_tl", 0.1),
    ("wbm_pulsating_sphere", 1e-4),
    ("refrig_co2_first_law", 0.5),
    ("post_asme_sec_viii", 1e-6),
    ("psycho_iso532_1_loudness", 2.5),
    ("chem_cantera_g6_kinetics", 0.2),
    ("thermal_jedec_2r_delphi", 0.01),
    ("comp_nafems_r0031_clt", 1e-6),
    ("mbs_leapfrog_explicit", 0.01),
    ("cad_e9_al6061_inertia", 1e-4),
];

/// Independent closed-form references: (benchmark id, value, unit as printed in the table).
fn closed_form_references() -> Vec<(&'static str, f64, &'static str)> {
    let v = 5.0;
    let rc_tau = v * (1.0 - (-1.0f64).exp());
    let m: f64 = (0.12f64 / 0.04).powi(2);
    let tl = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    let leap = 2.0 * PI * (1.0f64 / 100.0).sqrt();
    let (k, mass, c) = (2000.0f64, 10.0f64, 20.0f64);
    let zeta = c / (2.0 * (k * mass).sqrt());
    let td = 2.0 * PI / ((k / mass).sqrt() * (1.0 - zeta * zeta).sqrt());
    let bracket = (500.0f64.powi(2) + 2000.0f64.powi(2)).sqrt();
    vec![
        ("circuit_rc_step_tau", rc_tau, "V"),
        ("circuit_rlc_ac_zmin", 10.0, "Ohm"),
        ("gas_muffler_peak_tl", tl, "dB"),
        ("mbs_leapfrog_explicit", leap, "s"),
        ("mbs_spring_mass_period", td, "s"),
        ("fea_csg_bracket_eq", bracket, "N"),
        ("thermal_1d_conduction", 400.0, "K"),
        ("psycho_iso532_1_loudness", 4.0, "sone"),
        ("post_asme_sec_viii", 200e6, "Pa"),
    ]
}

#[test]
fn scorecard_all_benchmarks_meet_criterion() {
    let specs = benchmarks();
    assert!(specs.len() >= 19, "the table lists {} benchmarks, expected at least 19", specs.len());
    let cantera = omp::gas::cantera::available();

    // every benchmark of every domain, each bounded to 5 minutes
    let report = run_scorecard(&ScorecardOptions { domains: vec![], timeout_s: 300.0 }, |_| {});
    assert_eq!(report.total, specs.len(), "one outcome per benchmark");
    assert_eq!(report.outcomes.len(), specs.len());
    for (spec, out) in specs.iter().zip(&report.outcomes) {
        assert_eq!(spec.id, out.id, "outcomes follow the order of the table");
    }
    let ids: BTreeSet<&str> = specs.iter().map(|s| s.id).collect();
    assert_eq!(ids.len(), specs.len(), "benchmark ids are unique");
    let domains: BTreeSet<&str> = specs.iter().map(|s| s.domain).collect();
    assert!(domains.len() >= 15, "domains of the scorecard: {domains:?}");
    for d in &domains {
        assert!(report.outcomes.iter().any(|o| o.domain == *d), "domain {d} has no outcome");
    }

    // every outcome meets its own criterion
    let mut skipped_cantera = 0;
    for out in &report.outcomes {
        eprintln!(
            "scorecard {:<26} {:<8} {:>8.2} s  err {:?} % (tol {} %)",
            out.id,
            out.status.label(),
            out.wall_time_s,
            out.rel_error_pct,
            out.tol_pct
        );
        assert!(out.wall_time_s < 300.0, "{}: {:.1} s exceeds the 5-minute bound", out.id, out.wall_time_s);
        let spec = specs.iter().find(|s| s.id == out.id).unwrap();
        if out.status == BenchStatus::Skipped {
            assert!(
                spec.needs_cantera && !cantera,
                "{} was skipped but needs no missing piece: {:?}",
                out.id,
                out.detail
            );
            skipped_cantera += 1;
            continue;
        }
        assert_eq!(out.status, BenchStatus::Pass, "{} ({}) does not meet its criterion: {:?}", out.id, out.title, out);
        let err = out.rel_error_pct.unwrap_or_else(|| panic!("{}: no relative error reported", out.id));
        assert!(
            err.is_finite() && err <= out.tol_pct,
            "{}: error {err:.3e} % above its tolerance {} %",
            out.id,
            out.tol_pct
        );
    }
    if skipped_cantera > 0 {
        // a missing optional library is a visible skip, or a failure when the switch demands it
        require_or_skip("OMP_REQUIRE_CANTERA", cantera, "Cantera (benchmarks that need it were skipped)");
    }
    assert!(report.all_passed(), "scorecard report: {} failed", report.failed);

    // tolerances are not widened
    for spec in specs {
        let cap = TOL_CEILING_PCT
            .iter()
            .find(|(id, _)| *id == spec.id)
            .map(|c| c.1)
            .unwrap_or_else(|| panic!("benchmark {} has no tolerance ceiling in this test: add it", spec.id));
        assert!(spec.tol_pct <= cap, "{}: tolerance {} % was widened above the ceiling {cap} %", spec.id, spec.tol_pct);
    }

    // references agree with independent closed forms
    for (id, expect, unit) in closed_form_references() {
        let out = report.outcomes.iter().find(|o| o.id == id).unwrap_or_else(|| panic!("benchmark {id} missing"));
        let reference = out.reference.unwrap_or_else(|| panic!("{id}: no reference value"));
        assert_rel_close(reference, expect, 1e-7, &format!("{id} reference [{unit}] against the closed form"));
    }
}
