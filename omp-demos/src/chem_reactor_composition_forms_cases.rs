#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A constant-pressure hydrogen-air reactor started from mole fractions, mass fractions, burned products and air (cases), against the HP equilibrium.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen-air reactor initial composition - mole fractions, mass fractions, burned products and air (cases)",
        "One closed constant-pressure adiabatic reactor (h2o2 mechanism, 1100 K, 1 atm, 10 ms) started from four compositions selected by the cases of Reactor Time History: 'Mole fractions' and 'Mass fractions' read the same list 'H2:0.0285224, O2:0.2263540, N2:0.7451236', which is a stoichiometric hydrogen-air mixture only as mass fractions (as mole fractions it is a very lean mixture, φ = 0.063, 2.85 % H2 in 22.6 % O2); 'Burned fuel–air mixture (complete combustion)' starts from the products H2O + 1.88 N2 of stoichiometric H2-air; 'Air (oxidizer)' starts from O2:1, N2:3.76. Two Equilibrium Sweep components (HP, 1100 K start, mass and mole fractions) give the constant-pressure equilibrium of the two readings. Analytic checks. (1) Initial composition: mass reading X_H2 = 0.2959 (= 2/6.76, X_O2 = 0.1479), mole reading X_H2 = 0.02852; burned X_H2O = 1/2.88 = 0.3472 (simulated 0.347222); air X_O2 = 1/4.76 = 0.2101 (simulated 0.210084). (2) An adiabatic constant-pressure reactor ends at the HP equilibrium of its initial state: stoichiometric (mass reading) the reactor ignites after 90 µs and ends at 2728.85 K with X_H2O = 0.2779 against the equilibrium component's 2728.85 K and 0.27790 (the dissociated products, X_OH = 0.0236, X_H2 = 0.0385); the lean (mole reading) mixture ignites after 190 µs and ends at 1308.67 K (equilibrium 1308.77 K, the last 0.1 K is the slow recombination) with X_H2O = 0.02892 (equilibrium 0.02893; stoichiometry gives X_H2/(1 - X_H2/2) = 0.02893, the moles fall by half a mole per mole of H2 burned), and the temperature rise of 209 K matches the energy balance X_H2 × 247 kJ/mol / cp = 0.0285 × 247 kJ/mol / 34 J/(mol·K) = 207 K. (3) The burned and air mixtures hold no fuel-oxidizer pair, so nothing reacts: the temperature stays at 1100 K and the composition is unchanged. Look at the channels 'Reactor | T', 'X_H2O', 'X_H2' and the metrics 'Reactor | t_ign', 'T_final' next to 'Equilibrium HP stoich | T_eq' and 'Equilibrium HP lean | T_eq'.",
    );
    b.add(
        "chem_reactor",
        "Reactor",
        100.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", Value::Param("comp".into())),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_end", n(0.01)),
            ("n_out", i(500)),
            ("species", txt("H2, O2, H2O, OH, H, O")),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Equilibrium HP stoich",
        400.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(1100.0)),
            ("t_b", n(1100.0)),
            ("n", i(1)),
            (
                "mode",
                ch("HP: adiabatic, constant pressure (flame temperature)"),
            ),
            ("species", txt("H2O, OH, H2, O2")),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Equilibrium HP lean",
        400.0,
        260.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(1100.0)),
            ("t_b", n(1100.0)),
            ("n", i(1)),
            (
                "mode",
                ch("HP: adiabatic, constant pressure (flame temperature)"),
            ),
            ("species", txt("H2O, OH, H2, O2")),
        ],
    );
    b.p.cases.cases = ["Mole fractions", "Mass fractions", "Burned", "Air"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "comp".into(),
        description: String::new(),
        options: vec![
            "Fuel–air mixture".into(),
            "Air (oxidizer)".into(),
            "Burned fuel–air mixture (complete combustion)".into(),
            "Mole fractions".into(),
            "Mass fractions".into(),
        ],
        values: vec![
            "Mole fractions".into(),
            "Mass fractions".into(),
            "Burned fuel–air mixture (complete combustion)".into(),
            "Air (oxidizer)".into(),
        ],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.01;
    s.dt = 0.0001;
    s.out_dt = 0.0001;
    s.gravity = [0.0; 3];
    b.p
}
