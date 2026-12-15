#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Plenum filled through a throttle that follows a position schedule and emptied through a valve that follows a time function: a 5 bar, 300 K supply feeds a 50 L
/// plenum through a butterfly throttle (10 mm bore, 4 mm^2 idle bypass, C_d 0.85, Control = Position over time), a 20 mm valve (C_d 0.65, Control = Time function: a unit
/// pulse from 1 s to 3 s) lets it blow down to the 1 bar atmosphere. While the supply side is choked the plenum pressure rises linearly, dp/dt = gamma R T0 mdot / V
/// (adiabatic filling at the supply temperature); the discharge through the valve is isentropic and choked while p > 1.893 bar.
pub fn build() -> Project {
    let mut b = B::new(
        "Throttle position schedule and timed valve - plenum filling and blowdown (analytic choked flow)",
        concat!(
            "Supply (5 bar, 300 K air) - butterfly throttle - 50 L plenum - 20 mm dump valve - atmosphere (1 bar). The throttle follows the position schedule 0 % until 0.1 s, 100 % until 0.9 s and 0 % afterwards (Control = 'Position over time', 1 ms actuator lag), so the flow area is the 4 mm^2 idle bypass when 'closed' and pi d^2/4 + 4 mm^2 = 82.54 mm^2 when wide open; the valve opens at 1 s for 2 s (Control = 'Time function', pulse 1 from 1 to 3 s).
",
            "Analytic check: the open throttle is choked (p_plenum < 5 bar / 1.893 = 2.64 bar until 0.9 s), mdot = C_d A p0 sqrt(gamma/(R T0)) (2/(gamma+1))^((gamma+1)/(2(gamma-1))) = C_d = 0.85, A = 82.54 mm^2, p0 = 5 bar: 81.85 g/s (simulated 81.68 g/s, -0.2 %; the closed throttle leaks 3.97 g/s, simulated 3.96 g/s). The plenum pressure then rises at dp/dt = gamma R T0 mdot/V = 197.4 kPa/s (simulated 197.3 kPa/s between 0.2 and 0.9 s), reaching 258.8 kPa at 0.9 s (simulated 258.4 kPa) and 259.8 kPa at 1.0 s (simulated 259.4 kPa). After the valve opens the discharge is choked while p > 1.893 bar, and integrating the adiabatic energy and mass balances of the plenum with the choked flow gives 230.1 kPa at 1.1 s (simulated 229.8 kPa) and 204.3 kPa at 1.2 s (simulated 204.1 kPa), all within 0.2 %. After about 1.3 s the flow through the valve is subsonic, and the plenum settles at the atmospheric pressure (100.6 kPa at 3 s, 0.6 kPa above 1 bar from the 3.97 g/s idle bypass).",
        ),
    );
    let supply = b.add(
        "gas_ambient",
        "Supply",
        100.0,
        100.0,
        &[
            ("p", fc(500000.0)),
            ("T", fc(300.0)),
        ],
    );
    let throttle = b.add(
        "gas_throttle",
        "Throttle",
        300.0,
        100.0,
        &[
            ("d", n(0.01)),
            ("theta0", n(7.0)),
            ("bypass", n(4.0e-6)),
            ("cd", n(0.85)),
            ("control", ch("Position over time")),
            ("pos", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.1, 0.0], [0.1001, 100.0], [0.9, 100.0], [0.9001, 0.0], [5.0, 0.0]] })),
            ("tau", n(0.001)),
        ],
    );
    let plenum = b.add(
        "gas_volume",
        "Plenum",
        500.0,
        100.0,
        &[
            ("v", n(0.05)),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
        ],
    );
    let dump_valve = b.add(
        "gas_valve",
        "Dump valve",
        700.0,
        100.0,
        &[
            ("d", n(0.02)),
            ("cd", n(0.65)),
            ("control", ch("Time function")),
            ("f", f(FnSpec::Pulse { t_on: 1.0, t_off: 3.0, value: 1.0 })),
            ("check", no()),
        ],
    );
    let atmosphere = b.add(
        "gas_ambient",
        "Atmosphere",
        900.0,
        100.0,
        &[
            ("p", fc(100000.0)),
            ("T", fc(300.0)),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        500.0,
        260.0,
        &[
        ],
    );
    b.con(supply, "node", throttle, "a");
    b.con(throttle, "b", plenum, "a");
    b.con(plenum, "b", dump_valve, "a");
    b.con(dump_valve, "b", atmosphere, "node");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 3.0;
s.dt = 0.002;
s.out_dt = 0.01;
    b.p
}
