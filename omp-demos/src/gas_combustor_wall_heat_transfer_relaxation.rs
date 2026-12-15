#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Wall heat transfer of a closed stirred chamber (Gas Combustor, Wall = Heat transfer h A): a 2 L air chamber without flow, frozen composition, exchanges heat with a 600 K wall through
/// h A = 100 W/(m^2 K) x 0.03 m^2 = 3 W/K. With no flow the first law of the closed gas is m c_v(T) dT/dt = h A (T_w - T): T(t) relaxes to the wall temperature with the time constant
/// tau = m c_v/(h A), m = p V/(R T0). An adiabatic chamber of the same gas keeps its temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "Combustor wall heat transfer - closed chamber relaxing to a 600 K wall (analytic exponential)",
        concat!(
            "Three closed 2 L air chambers (1.0132 bar initial pressure, frozen composition, no inflow or outflow) with the wall model of the Gas Combustor: 'Heated chamber' starts at 300 K and 'Cooled chamber' at 900 K, both with Wall = 'Heat transfer (h·A)' (h = 100 W/(m^2 K), A = 0.03 m^2, T_wall = 600 K), and 'Adiabatic chamber' (Wall = 'Adiabatic') starts at 300 K.
",
            "Analytic check: a closed gas obeys m c_v(T) dT/dt = h A (T_wall - T) with m = p0 V/(R T0) (2.354 g at 300 K, 0.785 g at 900 K); for constant c_v the temperature relaxes exponentially, tau = m c_v/(hA) = 0.57 s for the heated chamber (m c_v about 1.7 J/K, 3 W/K). Integrating the equation with the temperature dependent c_v of air (c_p = 1.007, 1.014, 1.030, 1.051, 1.075, 1.099, 1.121 kJ/(kg K) at 300 to 900 K in steps of 100 K, Incropera and DeWitt, Fundamentals of Heat and Mass Transfer, Table A.4; R = 287.05 J/(kg K)) gives T = 475.0, 546.8, 590.1 and 598.1 K at 0.5, 1, 2 and 3 s for the heated chamber, simulated 474.5, 546.4, 590.0 and 598.1 K, and 626.6, 602.2, 600.0 and 600.0 K for the cooled chamber, simulated 626.9, 602.2, 600.0 and 600.0 K (within 0.1 %). The initial wall heat flow is h A (T_wall - T0) = +900 W into the heated gas and -900 W for the cooled gas; the adiabatic chamber stays at 300.0 K and 1.0132 bar.",
        ),
    );
    b.add(
        "gas_combustor",
        "Heated chamber",
        300.0,
        100.0,
        &[
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(100.0)),
            ("a_wall", n(0.03)),
            ("T_wall", n(600.0)),
            ("T0", n(300.0)),
            ("v", n(0.002)),
            ("fuel_in", ch("CH4")),
            ("fuel_flow", fc(0.0)),
            ("fuel_T", n(300.0)),
            ("chem", ch("None (frozen)")),
            ("ignite", n(0.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("p0", n(101320.0)),
        ],
    );
    b.add(
        "gas_combustor",
        "Cooled chamber",
        300.0,
        250.0,
        &[
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(100.0)),
            ("a_wall", n(0.03)),
            ("T_wall", n(600.0)),
            ("T0", n(900.0)),
            ("v", n(0.002)),
            ("fuel_in", ch("CH4")),
            ("fuel_flow", fc(0.0)),
            ("fuel_T", n(300.0)),
            ("chem", ch("None (frozen)")),
            ("ignite", n(0.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("p0", n(101320.0)),
        ],
    );
    b.add(
        "gas_combustor",
        "Adiabatic chamber",
        300.0,
        400.0,
        &[
            ("wall", ch("Adiabatic")),
            ("h_wall", n(100.0)),
            ("a_wall", n(0.03)),
            ("T0", n(300.0)),
            ("v", n(0.002)),
            ("fuel_in", ch("CH4")),
            ("fuel_flow", fc(0.0)),
            ("fuel_T", n(300.0)),
            ("chem", ch("None (frozen)")),
            ("ignite", n(0.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("p0", n(101320.0)),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        100.0,
        250.0,
        &[
        ],
    );
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 3.0;
s.dt = 0.01;
s.out_dt = 0.05;
    b.p
}
