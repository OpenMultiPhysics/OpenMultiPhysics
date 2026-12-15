#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A camless (electrohydraulic) valve actuator opens a valve against a linear, a coil-bind, a tabulated and a pneumatic spring; the held lift follows from the actuator force balance.
pub fn build() -> Project {
    let mut b = B::new(
        "Camless hydraulic valve actuator - four valve spring types against the static equilibrium",
        "Four identical camless valve actuators (150 mm² piston, 25 bar supply, 5 bar return, 20-600 crank degrees open at 3000 rpm, 0.6 ms valve-spool lag, snubbing over the last 1.5 mm) open a 55 g valve, each against a different spring. (1) Linear coil spring: preload 100 N, rate 30 N/mm. (2) Coil spring with coil bind: the same spring whose rate rises by 300 N/mm (to 330 N/mm) beyond 5 mm of compression, where the coils touch. (3) Tabulated force over compression: 100 N at 0 and 400 N at 10 mm (the same linear spring as a table). (4) Pneumatic (gas) spring of 200 mm² piston: 6.01 bar (absolute) and 1.1 cm³ initial volume, γ = 1.4, polytropic. Check: when the valve is held open the actuator force (25 - 5) bar × 150 mm² = 300 N balances the spring force; so the held lift is x = (300 - 100)/30 = 6.67 mm for the linear and tabulated springs (the table is the same line: 6.660 and 6.660 mm simulated, 6.667 mm static), 5.15 mm with coil bind (250 N at the 5 mm bind, the remaining 50 N at 330 N/mm: x = 5 + 50/330 = 5.152 mm; simulated mean over the last 3 ms 5.144 mm) and 2.77 mm for the gas spring (A·(p_0·(V_0/(V_0 - A·x))^γ - p_atm) = 300 N; simulated 2.760 mm), whose force rises faster than any mechanical spring because the small gas volume is compressed. The peak lifts are 6.69, 5.22, 6.69 and 2.83 mm.",
    );
    let c1 = b.add(
        "vt_actuator",
        "Actuator Coil",
        118.0,
        110.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(600.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(3000.0)),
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
    let c2 = b.add("vt_valve", "Valve Coil", 290.0, 110.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c3 = b.add("vt_spring", "Spring Coil", 462.0, 110.0, &[("type", ch("Linear coil spring")), ("damping", n(25.0)), ("mass", n(25.0)), ("preload", n(100.0)), ("rate", n(30.0))]);
    let c4 = b.add(
        "vt_actuator",
        "Actuator CoilBind",
        124.0,
        230.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(600.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(3000.0)),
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
    let c5 = b.add("vt_valve", "Valve CoilBind", 302.0, 230.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c6 = b.add(
        "vt_spring",
        "Spring CoilBind",
        474.0,
        230.0,
        &[("type", ch("Coil spring with coil bind")), ("damping", n(25.0)), ("mass", n(25.0)), ("preload", n(100.0)), ("rate", n(30.0)), ("bind_at", n(5.0)), ("bind_rate", n(300.0))],
    );
    let c7 = b.add(
        "vt_actuator",
        "Actuator Table",
        118.0,
        350.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(600.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(3000.0)),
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
    let c8 = b.add("vt_valve", "Valve Table", 290.0, 350.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c9 = b.add(
        "vt_spring",
        "Spring Table",
        462.0,
        350.0,
        &[("type", ch("Force over compression (table)")), ("damping", n(25.0)), ("mass", n(25.0)), ("table", f(FnSpec::Table { pts: vec![[0.0, 100.0], [10.0, 400.0]] }))],
    );
    let c10 = b.add(
        "vt_actuator",
        "Actuator Pneumatic",
        128.0,
        470.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(600.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", fc(3000.0)),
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
    let c11 = b.add("vt_valve", "Valve Pneumatic", 310.0, 470.0, &[("mass", n(55.0)), ("k_tip", n(300000.0)), ("zeta", n(0.05)), ("tip_lash", n(0.0)), ("k_seat", n(500000.0)), ("seat_zeta", n(0.4))]);
    let c12 = b.add(
        "vt_spring",
        "Spring Pneumatic",
        486.0,
        470.0,
        &[("type", ch("Pneumatic (gas spring)")), ("damping", n(25.0)), ("mass", n(25.0)), ("area", n(200.0)), ("p0", n(6.01325)), ("v0", n(1.1)), ("gamma", n(1.4))],
    );
    b.con(c1, "valve", c2, "actuator");
    b.con(c3, "valve", c2, "spring");
    b.con(c4, "valve", c5, "actuator");
    b.con(c6, "valve", c5, "spring");
    b.con(c7, "valve", c8, "actuator");
    b.con(c9, "valve", c8, "spring");
    b.con(c10, "valve", c11, "actuator");
    b.con(c12, "valve", c11, "spring");
    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.034;
    s.dt = 1e-05;
    s.out_dt = 0.0001;
    s.gravity = [0.0; 3];
    b.p
}
