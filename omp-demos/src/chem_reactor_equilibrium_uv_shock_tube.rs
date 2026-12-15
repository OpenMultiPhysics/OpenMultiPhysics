#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A stoichiometric hydrogen-air charge at 1000 K and 1 atm ignites in a constant-volume reactor and in the reflected-shock model of a shock tube; the end state is compared with the UV equilibrium at the same initial pressure.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen explosion - constant-volume and shock-tube reactors against UV equilibrium over a pressure sweep",
        "A stoichiometric H2-air mixture at 1000 K and 101 325 Pa (H2/O2 mechanism of 10 species) reacts in a closed reactor over 10 ms. The reactor type is a case parameter: constant volume (adiabatic) and the shock tube model (constant-volume reaction behind the reflected shock). A chemical equilibrium calculator sweeps the initial pressure from 1 atm to 20 bar at the same UV state (adiabatic, constant volume). Checks: (1) the ignition delay of both reactor types is 0.31 ms at 1000 K (3.05e-4 s, 3.0535e-4 s: the two reactors solve the same constant-volume problem); (2) after ignition the reactor relaxes to chemical equilibrium of the explosion: T = 2908.6 K and p = 2.626 bar, equal to the UV equilibrium value of the sweep at 1 atm (2908.62 K, 2.62594e5 Pa), the mole number falls to 0.89 of the initial one by the reaction (0.85 without dissociation, H2 + ½ O2 gives H2O); (3) the equilibrium temperature of the sweep rises with the initial pressure because dissociation is suppressed (3163.5 K at 20 bar). The 'Reactor' result channels (species, temperature, pressure) and the 'UVEquilibrium' sweep curves are the outputs.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        60.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("p_amb", n(101325.0)),
            ("T_amb", n(1000.0)),
        ],
    );
    let feed = b.add(
        "gas_ambient",
        "MixtureFeed",
        120.0,
        220.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 1000.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
        ],
    );
    let rx = b.add(
        "chem_reactor",
        "Reactor",
        380.0,
        140.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("T0", n(1000.0)),
            ("p0", n(101325.0)),
            ("reactor", Value::Param("rtype".into())),
            ("t_end", n(0.01)),
            ("n_out", i(1000)),
            ("species", txt("H2, O2, H2O, OH, H, O")),
            ("v", n(0.001)),
        ],
    );
    let eq = b.add(
        "chem_equilibrium",
        "UVEquilibrium",
        380.0,
        300.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("T0", n(1000.0)),
            ("p0", n(101325.0)),
            ("sweep", ch("Pressure")),
            ("p_a", n(101325.0)),
            ("p_b", n(2000000.0)),
            ("n", i(5)),
            ("mode", ch("UV: adiabatic, constant volume (explosion)")),
            ("species", txt("H2O, OH, H2, O2")),
        ],
    );
    b.con(feed, "node", rx, "gas");
    b.con(feed, "node", eq, "gas");

    b.p.cases.cases = ["Constant volume", "Shock tube"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "rtype".into(),
        description: "".into(),
        options: vec!["Constant volume (adiabatic)", "Shock tube (reflected-shock constant volume)"].into_iter().map(String::from).collect(),
        values: vec!["Constant volume (adiabatic)", "Shock tube (reflected-shock constant volume)"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.01;
    s.dt = 1e-05;
    s.out_dt = 1e-05;
    b.p
}
