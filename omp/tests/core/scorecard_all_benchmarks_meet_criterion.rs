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
//! 4. the reference value of twelve benchmarks equals an independent closed form written out below, so a wrong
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
//!    * Helmholtz pair of radius R = 0.08 m (coil separation R), N = 100 turns, I = 2 A: on-axis midpoint field
//!      B_z = (4/5)^(3/2) mu0 N I / R = 0.715542 * 4 pi e-7 * 200 / 0.08 = 2.24794e-3 T (Biot-Savart on the axis);
//!    * Euler-Bernoulli cantilever, L = 6 m, 0.05 x 0.3 m section bending about the weak axis (I = 0.3 * 0.05^3 / 12),
//!      E = 100 MPa, rho = 1000 kg/m^3: f1 = (beta1 L)^2 / (2 pi L^2) sqrt(E I / (rho A)) with beta1 L = 1.875104
//!      (root of 1 + cos x cosh x = 0, Blevins 1979), giving f1 = 0.070949 Hz;
//!    * Timoshenko cantilever tip deflection F L^3 / (3 E I) + F L / (kappa G A), F = 1 kN, L = 1 m, 0.05 m square
//!      section, E = 210 GPa, nu = 0.3, Cowper (1966) shear coefficient kappa = 10 (1 + nu) / (12 + 11 nu);
//! 5. each benchmark finishes inside its 5-minute bound (the wall time of every benchmark is printed with the
//!    outcome: the whole table takes a few seconds in release mode).

use crate::common::*;
use omp::scorecard::{BenchStatus, ScorecardOptions, benchmarks, run_scorecard};
use std::collections::BTreeSet;
use std::f64::consts::PI;

/// Ceiling of `tol_pct` per benchmark id [%], equal to the value in the table: round-off level for closed forms, up
/// to 0.15 % where the benchmark resolves a discretization (time step, mesh), 2.5 % for the Zwicker loudness method
/// against the definition of the sone scale. Raising a tolerance in the table fails this test.
const TOL_CEILING_PCT: &[(&str, f64)] = &[
    ("fea_csg_bracket_eq", 1e-4),
    ("fea_timoshenko_tip", 0.02),
    ("modal_cantilever_f1", 0.02),
    ("mbs_spring_mass_period", 0.15),
    ("circuit_rc_step_tau", 0.01),
    ("circuit_rlc_ac_zmin", 0.01),
    ("mag_ccore_saturation", 0.01),
    ("mag_helmholtz_3d_bz", 0.05),
    ("thermal_1d_conduction", 1e-4),
    ("gas_muffler_peak_tl", 0.01),
    ("wbm_pulsating_sphere", 1e-4),
    ("refrig_co2_first_law", 0.01),
    ("post_asme_sec_viii", 1e-6),
    ("psycho_iso532_1_loudness", 2.5),
    ("chem_cantera_g6_kinetics", 0.01),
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
    // Helmholtz pair on the axis midpoint
    let helmholtz = 0.8f64.powf(1.5) * 4.0e-7 * PI * 100.0 * 2.0 / 0.08;
    // Euler-Bernoulli first bending frequency of the weak-axis cantilever
    let (l, w, h, e, rho) = (6.0f64, 0.05f64, 0.3f64, 100e6f64, 1000.0f64);
    let beta1_l = 1.875_104_068_711_961f64;
    let f1 = beta1_l * beta1_l / (2.0 * PI * l * l) * (e * (h * w.powi(3) / 12.0) / (rho * w * h)).sqrt();
    // Timoshenko tip deflection: bending plus shear
    let (lt, ws, et, nu, ft) = (1.0f64, 0.05f64, 2.1e11f64, 0.3f64, 1000.0f64);
    let (at, it) = (ws * ws, ws.powi(4) / 12.0);
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let tip = ft * lt.powi(3) / (3.0 * et * it) + ft * lt / (kappa * et / (2.0 * (1.0 + nu)) * at);
    vec![
        ("mag_helmholtz_3d_bz", helmholtz, "T"),
        ("modal_cantilever_f1", f1, "Hz"),
        ("fea_timoshenko_tip", tip, "m"),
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
