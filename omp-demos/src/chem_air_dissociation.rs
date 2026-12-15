#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Equilibrium composition of air from 500 K to 6000 K.
pub fn build() -> Project {
    let mut b = B::new(
        "Dissociation of air at high temperature (equilibrium composition)",
        "Equilibrium composition of dry air (O2 : N2 : Ar = 1 : 3.76 : 0.045) at 1 atm from 500 K to 6000 K. Oxygen dissociates first (O2 → 2 O above ≈ 2500 K), nitric oxide forms around 2500–4000 K (the thermal NO of engines and flames), nitrogen starts to dissociate above ≈ 4500 K and ionization is not included. Shows the high-temperature limit of ideal-gas models: the mean molar mass drops and the specific heat jumps. Needs Cantera.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        80.0,
        &[
            ("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("p_amb", n(101325.0)),
            ("T_amb", n(500.0)),
        ],
    );
    let feed = b.add(
        "gas_ambient",
        "AirFeed",
        120.0,
        220.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 500.0 })),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let eq = b.add(
        "chem_equilibrium",
        "Air equilibrium",
        380.0,
        220.0,
        &[
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("sweep", ch("Temperature")),
            ("t_a", n(500.0)),
            ("t_b", n(6000.0)),
            ("n", i(45)),
            ("mode", ch("TP: fixed temperature and pressure")),
            ("p0", n(101325.0)),
            ("species", Value::Text("N2, O2, NO, O, N".into())),
        ],
    );
    b.con(feed, "node", eq, "gas");
    b.p.study.kind = StudyKind::Static;
    b.p
}
