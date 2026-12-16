//! Ignition of stoichiometric hydrogen–air from 1100 K, 1 atm (Cantera, GRI-Mech 3.0): the three chemistry study
//! components describe the same physics through different code paths and must agree with each other.
//! * `chem_ignition` (Cantera ignition-delay search, steepest temperature rise, constant pressure and constant volume),
//! * `chem_reactor` (a transient constant-pressure adiabatic reactor, 20 ms output in 1 μs steps; its `t_ign` is the time of the
//!   steepest temperature rise and `T_final` the temperature at the end),
//! * `chem_equilibrium` (HP equilibrium of the same unburned mixture).
//!
//! References and tolerances:
//! * Same ignition criterion, same mixture, same pressure: the constant-pressure delay of the ignition study equals the
//!   reactor's `t_ign` to the output resolution of the reactor: 1 μs of τ = 89 μs is 1.1 %, tolerance 2 % (observed 0.12 %).
//! * Constant volume (the burning gas is compressed and heated by the pressure rise) ignites earlier than constant
//!   pressure (the gas expands and cools while it releases heat): τ_cv < τ_cp, as in the standard reactor comparison of the
//!   Cantera documentation (observed τ_cv/τ_cp = 0.97). Both lie within 10 – 1000 μs for H2–air at 1100 K.
//! * A constant-pressure adiabatic reactor conserves enthalpy and relaxes to the HP equilibrium state: after 20 ms (≫ the 89 μs
//!   delay and the ≈ 1 ms recombination time) the reactor temperature equals the equilibrium temperature to 0.5 K
//!   (observed 2·10⁻⁵ K) and the pressure is unchanged (10⁻⁶). The HP equilibrium flame temperature of this mixture (from
//!   1100 K) lies between 2600 K and 2800 K.
//!
//! Skipped without Cantera. Run: three components in one static study, about 1 s in release mode.

use crate::common::*;

/// Attributes of the stoichiometric H2–air mixture at 1100 K, 1 atm, plus `extra`.
fn common(extra: Vec<(&'static str, Value)>) -> Vec<(&'static str, Value)> {
    let mut v = vec![("fuel", Value::Text("H2".into())), ("phi", n(1.0)), ("p0", n(101325.0)), ("T0", n(1100.0))];
    v.extend(extra);
    v
}

fn ign(react: &str) -> Vec<(&'static str, Value)> {
    common(vec![
        ("t_a", n(1100.0)),
        ("t_b", n(1100.0)),
        ("n", i(1)),
        ("reactor", ch(react)),
        ("t_max", n(0.01)),
        ("xaxis", ch("Temperature T [K]")),
    ])
}

#[test]
fn ignition_study_reactor_and_equilibrium_agree() {
    if !crate::require_cantera() {
        return;
    }
    let mut b = B::new("H2–air ignition: study components", "");
    b.add("chem_ignition", "Ign CP", 0.0, 0.0, &ign("Constant pressure (adiabatic)"));
    b.add("chem_ignition", "Ign CV", 0.0, 100.0, &ign("Constant volume (adiabatic)"));
    b.add(
        "chem_reactor",
        "Reactor",
        0.0,
        200.0,
        &common(vec![
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_end", n(0.02)),
            ("n_out", i(20000)),
            ("species", Value::Text("H2, O2, H2O".into())),
        ]),
    );
    b.add(
        "chem_equilibrium",
        "Equilibrium",
        0.0,
        300.0,
        &common(vec![
            ("sweep", ch("Equivalence ratio φ")),
            ("phi_a", n(1.0)),
            ("phi_b", n(1.0)),
            ("n", i(1)),
            ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
            ("species", Value::Text("H2O".into())),
        ]),
    );
    b.p.study.kind = StudyKind::Static;
    let r = run(&b.p, 0);

    let tau_cp = metric(&r, "Ign CP", "τ_ign at the first temperature");
    let tau_cv = metric(&r, "Ign CV", "τ_ign at the first temperature");
    let t_ign = metric(&r, "Reactor", "t_ign (steepest T rise)");
    assert!(tau_cp > 1e-5 && tau_cp < 1e-3, "constant-pressure delay {tau_cp} s");
    assert!(rel(tau_cp, t_ign) < 0.02, "ignition-study delay {tau_cp} s vs reactor t_ign {t_ign} s");
    assert!(
        tau_cv > 1e-5 && tau_cv < tau_cp,
        "constant-volume delay {tau_cv} s should be shorter than the constant-pressure {tau_cp} s"
    );

    let t_final = metric(&r, "Reactor", "T_final");
    let t_eq = metric(&r, "Equilibrium", "T_eq");
    assert!(t_eq > 2600.0 && t_eq < 2800.0, "HP equilibrium temperature {t_eq} K");
    assert!((t_final - t_eq).abs() < 0.5, "reactor temperature after 20 ms {t_final} K vs HP equilibrium {t_eq} K");
    assert!(
        rel(metric(&r, "Reactor", "p_final"), 101325.0) < 1e-6,
        "reactor pressure {} Pa",
        metric(&r, "Reactor", "p_final")
    );
}
