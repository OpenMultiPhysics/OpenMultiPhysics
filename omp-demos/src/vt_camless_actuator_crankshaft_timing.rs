#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Camless electro-hydraulic valve actuator whose open and close timing comes from the angle of a Chrono crankshaft (Speed drive = Shaft interface), next
/// to an identical actuator timed by the equivalent speed function. A speed motor turns the crankshaft at a constant speed; the supply spool opens at 20 deg and
/// closes at 400 deg of a 720 deg cycle. The held lift follows from the force balance of the piston: (p_supply - p_return) A = F_spring(x), i.e.
/// x = ((25 - 5) bar x 150 mm^2 - 100 N) / 30 N/mm = 6.667 mm for the linear spring (the hydraulic chamber of the piston is the first-order actuator).
pub fn build() -> Project {
    let mut b = B::new(
        "Camless valve actuator timed by a crankshaft - Chrono shaft interface against a speed function",
        concat!(
            "A speed motor spins a crankshaft (0.1 kg m^2) at 1500, 3000 or 4500 rpm (cases). Actuator A takes its timing from that shaft (Speed drive = 'Shaft interface (Chrono shaft)': the supply spool opens at 20 deg and the drain at 400 deg of the 720 deg cycle read from the shaft angle), actuator B from the speed function with the same rpm; both are otherwise identical (150 mm^2 piston, 25 bar supply, 5 bar return, 0.6 ms spool lag, 2 cm^3 chamber, 55 g valve, linear spring 100 N + 30 N/mm).
",
            "Analytic check: when the valve is held open the actuator force (25 - 5) bar x 150 mm^2 = 300 N balances the spring force, so the held lift is x = (300 - 100)/30 = 6.667 mm. The window of 380 deg lasts 42 ms at 1500 rpm and 21 ms at 3000 rpm, long enough for the chamber pressure to reach the supply pressure (24.9 and 25.0 bar at the end of the window) and the peak lift is 6.694 mm in both cases (0.4 % above the static value, the overshoot of the first-order lag). At 4500 rpm the window is only 14 ms: the chamber pressure rises to 24.2 bar at the end and the peak lift is 6.245 mm, 6.3 % below the static lift. The shaft-timed actuator A and the speed-function actuator B give identical lifts (6.694, 6.694 and 6.245 mm) and the crankshaft angle after 0.1 s is omega t (15.71, 31.42 and 47.12 rad), so the shaft interface reproduces the speed function exactly when the shaft turns at the speed of the motor.",
        ),
    );
    let crank_drive = b.add(
        "motor_speed",
        "Crank drive",
        0.0,
        100.0,
        &[
            ("speed", Value::Param("w".into())),
        ],
    );
    let crankshaft = b.add(
        "shaft",
        "Crankshaft",
        200.0,
        100.0,
        &[
            ("inertia", n(0.1)),
            ("angle0", n(0.0)),
            ("speed0", Value::Param("w".into())),
        ],
    );
    let actuator_a = b.add(
        "vt_actuator",
        "Actuator A",
        420.0,
        0.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(400.0)),
            ("speed_drive", ch("Shaft interface (Chrono shaft)")),
            ("period", n(720.0)),
            ("area", n(150.0)),
            ("v0", n(2.0)),
            ("bulk", n(1.4)),
            ("rho", n(850.0)),
            ("cd", n(0.7)),
            ("p_supply", n(25.0)),
            ("p_return", n(5.0)),
            ("a_supply", n(3.0)),
            ("a_drain", n(3.0)),
            ("tau", n(0.0006)),
            ("snub_lift", n(1.5)),
            ("snub_frac", n(0.15)),
        ],
    );
    let valve_a = b.add(
        "vt_valve",
        "Valve A",
        620.0,
        0.0,
        &[
            ("mass", n(55.0)),
            ("k_tip", n(300000.0)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(500000.0)),
            ("seat_zeta", n(0.4)),
        ],
    );
    let spring_a = b.add(
        "vt_spring",
        "Spring A",
        800.0,
        0.0,
        &[
            ("type", ch("Linear coil spring")),
            ("damping", n(25.0)),
            ("mass", n(25.0)),
            ("preload", n(100.0)),
            ("rate", n(30.0)),
        ],
    );
    let actuator_b = b.add(
        "vt_actuator",
        "Actuator B",
        420.0,
        200.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(400.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", Value::Param("rpm".into())),
            ("angle0", n(0.0)),
            ("period", n(720.0)),
            ("area", n(150.0)),
            ("v0", n(2.0)),
            ("bulk", n(1.4)),
            ("rho", n(850.0)),
            ("cd", n(0.7)),
            ("p_supply", n(25.0)),
            ("p_return", n(5.0)),
            ("a_supply", n(3.0)),
            ("a_drain", n(3.0)),
            ("tau", n(0.0006)),
            ("snub_lift", n(1.5)),
            ("snub_frac", n(0.15)),
        ],
    );
    let valve_b = b.add(
        "vt_valve",
        "Valve B",
        620.0,
        200.0,
        &[
            ("mass", n(55.0)),
            ("k_tip", n(300000.0)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(500000.0)),
            ("seat_zeta", n(0.4)),
        ],
    );
    let spring_b = b.add(
        "vt_spring",
        "Spring B",
        800.0,
        200.0,
        &[
            ("type", ch("Linear coil spring")),
            ("damping", n(25.0)),
            ("mass", n(25.0)),
            ("preload", n(100.0)),
            ("rate", n(30.0)),
        ],
    );
    b.con(crank_drive, "out", crankshaft, "shaft");
    b.con(actuator_a, "timing", crankshaft, "shaft");
    b.con(actuator_a, "valve", valve_a, "actuator");
    b.con(spring_a, "valve", valve_a, "spring");
    b.con(actuator_b, "valve", valve_b, "actuator");
    b.con(spring_b, "valve", valve_b, "spring");
    b.p.cases.cases = vec![Case { name: "1500 rpm".into(), active: true }, Case { name: "3000 rpm".into(), active: true }, Case { name: "4500 rpm".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "rpm".into(), unit: "rpm".into(), description: String::new(), values: vec![1500.0, 3000.0, 4500.0] },
        CaseParam { name: "w".into(), unit: "rad/s".into(), description: String::new(), values: vec![157.0796327, 314.1592654, 471.238898] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.1;
s.dt = 1.0e-5;
s.out_dt = 0.0001;
    b.p
}
