#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Methane–air flame temperature and burned-gas composition versus equivalence ratio.
pub fn build() -> Project {
    let mut b = B::new(
        "Adiabatic flame temperature and equilibrium composition (CH4–air)",
        "Chemical equilibrium of methane–air (GRI-Mech 3.0 thermodynamics, Cantera) at 300 K and 1 atm versus equivalence ratio. HP: the adiabatic flame temperature at constant pressure peaks slightly rich of stoichiometry (≈ 2225 K at φ = 1, ≈ 2232 K at φ ≈ 1.05); UV: the constant-volume explosion temperature and pressure of the same mixtures (≈ 2 600 K and ≈ 8.7 bar per bar of initial pressure at φ = 1). The curves give the burned-gas mole fractions: CO2 and H2O peak at φ = 1, O2 disappears rich of stoichiometry where CO and H2 take its place, and NO has its maximum on the lean side where the flame is hot and oxygen is present. Needs Cantera for the dissociation; without it complete combustion is used.",
    );
    b.add(
        "chem_equilibrium",
        "Flame HP",
        100.0,
        100.0,
        &[
            ("sweep", ch("Equivalence ratio φ")),
            ("phi_a", n(0.4)),
            ("phi_b", n(1.8)),
            ("n", i(29)),
            ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
            ("fuel", Value::Text("CH4".into())),
            ("T0", n(300.0)),
            ("p0", n(101325.0)),
            ("species", Value::Text("CO2, H2O, CO, H2, O2, NO, OH, H".into())),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Explosion UV",
        100.0,
        300.0,
        &[
            ("sweep", ch("Equivalence ratio φ")),
            ("phi_a", n(0.4)),
            ("phi_b", n(1.8)),
            ("n", i(29)),
            ("mode", ch("UV: adiabatic, constant volume (explosion)")),
            ("fuel", Value::Text("CH4".into())),
            ("T0", n(300.0)),
            ("p0", n(101325.0)),
            ("species", Value::Text("CO2".into())),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}
