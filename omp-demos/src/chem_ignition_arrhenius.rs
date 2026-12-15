#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Ignition delay versus temperature (Arrhenius plot), hydrogen and methane.
pub fn build() -> Project {
    let mut b = B::new(
        "Ignition delay versus temperature (Arrhenius plot)",
        "Auto-ignition delay of stoichiometric hydrogen–air (h2o2 mechanism, 1 atm) and methane–air (GRI-Mech 3.0, 20 atm) mixtures in an adiabatic constant-volume reactor, plotted against 1000/T. The delay is the time of the steepest temperature rise. The delays fall from milliseconds near 1000 K to microseconds at 1800 K; methane follows a nearly straight Arrhenius line (apparent activation energy ≈ 160 kJ/mol, in the metrics), hydrogen at 1 atm bends upward at low temperature where chain termination competes with branching (≈ 97 kJ/mol over the range). Needs Cantera.",
    );
    let h2_feed = b.add(
        "gas_ambient",
        "H2AirFeed",
        120.0,
        120.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 1100.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
        ],
    );
    let h2_ign = b.add(
        "chem_ignition",
        "H2-air 1 atm",
        380.0,
        120.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("p0", n(101325.0)),
            ("t_a", n(950.0)),
            ("t_b", n(1800.0)),
            ("n", i(12)),
            ("t_max", n(0.1)),
        ],
    );
    let ch4_feed = b.add(
        "gas_ambient",
        "CH4AirFeed",
        120.0,
        300.0,
        &[
            ("p", f(FnSpec::Const { v: 2026500.0 })),
            ("T", f(FnSpec::Const { v: 1100.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let ch4_ign = b.add(
        "chem_ignition",
        "CH4-air 20 atm",
        380.0,
        300.0,
        &[
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
            ("p0", n(2026500.0)),
            ("t_a", n(1100.0)),
            ("t_b", n(1800.0)),
            ("n", i(10)),
            ("t_max", n(0.5)),
        ],
    );
    b.con(h2_feed, "node", h2_ign, "gas");
    b.con(ch4_feed, "node", ch4_ign, "gas");
    b.p.study.kind = StudyKind::Static;
    b.p
}
