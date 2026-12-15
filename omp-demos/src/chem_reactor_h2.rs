#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Constant-pressure auto-ignition of hydrogen–air.
pub fn build() -> Project {
    let mut b = B::new(
        "Constant-pressure reactor - hydrogen-air auto-ignition",
        "Stoichiometric hydrogen–air at 1100 K and 1 atm in an adiabatic constant-pressure reactor (h2o2 mechanism, Cantera). After an induction period of ≈ 90 µs in which the radicals H, O and OH build up, the mixture ignites: the temperature rises to the adiabatic flame temperature at constant pressure (≈ 2 700 K after 0.5 ms, still recombining towards the ≈ 2 800 K equilibrium) and the density falls accordingly, H2 and O2 are consumed into H2O and the radicals pass through a maximum. Compare with the constant-volume case (Reactor setting) where the pressure also rises. Metric: the ignition time. Needs Cantera.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        80.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("p_amb", n(101325.0)),
            ("T_amb", n(1100.0)),
        ],
    );
    let feed = b.add(
        "gas_ambient",
        "MixtureFeed",
        120.0,
        220.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 1100.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
        ],
    );
    let rx = b.add(
        "chem_reactor",
        "Reactor",
        380.0,
        220.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_end", n(5e-4)),
            ("n_out", i(1000)),
            ("species", Value::Text("H2, O2, H2O, OH, H, O".into())),
        ],
    );
    b.con(feed, "node", rx, "gas");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5e-4;
    // the reactor integrates on its own (n_out output points); the study step only paces the run
    s.dt = 5e-7;
    s.out_dt = 5e-7;
    b.p
}
