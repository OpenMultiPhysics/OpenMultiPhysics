#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Laminar flame speed of methane–air and hydrogen–air versus equivalence ratio.
pub fn build() -> Project {
    let mut b = B::new(
        "Laminar flame speed versus equivalence ratio",
        "Burning velocity of freely propagating premixed flames at 300 K and 1 atm (Cantera 1D flame, mixture-averaged transport): methane–air with GRI-Mech 3.0 is ≈ 0.38 m/s at φ = 1, peaks slightly rich of stoichiometry (φ ≈ 1.1) and falls to ≈ 0.12 m/s at φ = 0.6; hydrogen–air with the h2o2 mechanism is much faster (≈ 2.3 m/s at φ = 1, peaking at ≈ 3.1 m/s near φ = 1.6). The adiabatic flame temperature of the same mixtures is on the second plot. Each flame takes seconds. Needs Cantera.",
    );
    b.add(
        "chem_flame",
        "CH4-air",
        100.0,
        100.0,
        &[("sweep", ch("Equivalence ratio φ")), ("phi_a", n(0.6)), ("phi_b", n(1.4)), ("n", i(9)), ("fuel", Value::Text("CH4".into())), ("T0", n(300.0)), ("p0", n(101325.0))],
    );
    b.add(
        "chem_flame",
        "H2-air",
        100.0,
        300.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("sweep", ch("Equivalence ratio φ")),
            ("phi_a", n(0.4)),
            ("phi_b", n(2.0)),
            ("n", i(9)),
            ("fuel", Value::Text("H2".into())),
            ("T0", n(300.0)),
            ("p0", n(101325.0)),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}
