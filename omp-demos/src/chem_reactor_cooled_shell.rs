#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Auto-ignition of hydrogen–air in a reactor whose wall heat flows into a thermal mass through the 'heat' interface.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen-air reactor with a heat-sink shell - ignition and wall heat through the heat interface",
        "Stoichiometric hydrogen–air at 1100 K and 1 atm ignites in a 1 L constant-pressure reactor (h2o2 mechanism, Cantera; mass 0.23 g). Its wall (h = 200 W/(m²·K), A = 0.05 m², h·A = 10 W/K) is wired through the 'heat' interface to a Thermal Mass of 100 J/K (the shell) at 300 K. After the ignition at ≈ 90 µs the gas reaches ≈ 2700 K and then gives its heat to the shell with the time constant m·c_p/(h·A) ≈ 0.03 s: the gas cools down to the shell temperature and the shell warms by the heat released and sensibly stored in the gas, ≈ 1 kJ / (100 J/K) ≈ 10 K (the run gives 1059 J and 10.6 K; hand estimate: 3.4 MJ/kg fuel energy of the mixture plus the sensible heat of the reactants above 300 K, times the mass). The reactor and the node are coupled explicitly with the study step (20 µs) and the energy the exchange leaves over is carried to the next step, so the heat the gas loses is exactly the heat the shell gains: watch 'wall heat flow' of the Reactor (heat into the gas, negative here) and the shell temperature. Open the Pathways panel of the Chemistry tab for the reaction paths of H and O at the ignition, the peak of the heat release and the end of the run. Needs Cantera.",
    );
    let r = b.add(
        "chem_reactor",
        "Reactor",
        100.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("species", Value::Text("H2, O2, H2O, OH, H, O".into())),
            ("v", n(1e-3)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(200.0)),
            ("a_wall", n(0.05)),
        ],
    );
    let shell = b.add("th_mass", "Shell", 300.0, 100.0, &[("c", n(100.0)), ("T0", n(300.0))]);
    b.con(r, "heat", shell, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 2e-5;
    s.out_dt = 2e-5;
    b.p
}
