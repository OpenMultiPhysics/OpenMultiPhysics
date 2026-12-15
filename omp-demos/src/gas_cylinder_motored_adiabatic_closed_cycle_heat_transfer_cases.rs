#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Closed motored cylinder: with both valves closed and no combustion, an adiabatic cylinder follows a reversible isentropic compression and expansion of the ideal-gas mixture, so p V^gamma(T) = const with the temperature-dependent heat capacities; the cycle returns to its start state and the net work is zero (Heywood, Internal Combustion Engine Fundamentals, ch. 4 and 14; air as 79 % N2 and 21 % O2 with NASA polynomial heat capacities).
pub fn build() -> Project {
    let mut b = B::new(
        "Motored closed cylinder - adiabatic isentropic cycle against Woschni and Hohenberg wall heat transfer (cases)",
        concat!(
            "A closed engine cylinder (86 mm bore and stroke, rod 145 mm, compression ratio 10, 1500 rpm) is motored without combustion ('Motored (no combustion)'): intake and exhaust valve lifts are set to zero so no gas leaves, and the charge is air at 1 bar and 300 K at bottom dead centre at t = 0. 80 ms are simulated, one four-stroke cycle of two compression-expansion loops. The cases select the wall heat transfer model 'Adiabatic', 'Woschni' and 'Hohenberg' with a 300 K wall.
",
            "Analytic check for the adiabatic case: the isentropic compression with the heat capacities of air (an energy integral of c_v/T with the NASA polynomials of N2 and O2) over the volume ratio 10 gives T = 727.24 K and p = 24.241 bar at top dead centre (an effective gamma of 1.385; the constant-gamma value 1.4 would give 25.12 bar); simulated 727.24 K and 24.2405 bar. After the two loops the state returns to 99.9998 kPa and 300.000 K, and the net work over the second loop is -0.6 J against about 200 J of compression work (numerical). The correlation cases lose heat to the cold wall: the first peak pressure falls to 23.39 bar (Woschni) and 22.78 bar (Hohenberg), the temperature at the end of the run to 262.9 K and 244.1 K, and the loop work to -8.8 J and -13.4 J.",
        ),
    );
    b.add(
        "gas_cylinder",
        "Cylinder",
        300.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("phase", n(180.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", Value::Param("ht".into())),
            ("T_wall", n(300.0)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("comp", ch("Air")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        300.0,
        380.0,
        &[
            ("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")),
            ("chem_tmin", n(800.0)),
        ],
    );
    b.p.cases.cases = vec![Case { name: "Adiabatic".into(), active: true }, Case { name: "Woschni".into(), active: true }, Case { name: "Hohenberg".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "ht".into(), description: String::new(), options: vec!["Adiabatic".into(), "Woschni".into(), "Hohenberg".into()], values: vec!["Adiabatic".into(), "Woschni".into(), "Hohenberg".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.08;
s.dt = 2.0e-5;
s.out_dt = 0.0001;
    b.p
}
