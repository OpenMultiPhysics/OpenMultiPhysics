//! The outputs at t = 0 show the initial conditions (pre-charged capacitors, inductors with a start current), not zeros:
//! * 5 V capacitor discharging through 10 Ω: R current 0.5 A, capacitor voltage 5 V at t = 0, then 5·exp(−t/RC);
//! * inductor with 2 A in a loop with 5 Ω: R current 2 A, R voltage 10 V at t = 0, then 2·exp(−t·R/L), L = 0.1 H;
//! * the `el_buck` example (C1 starts at 11.8 V, L1 at 5 A, load 2.4 Ω): load current 11.8/2.4 = 4.9167 A, C1 voltage
//!   11.8 V and L1 current 5 A at the first output point.
//! Tolerance 1e-4 relative at t = 0 (the engine probes the initial state with a 1 µs step), 1 % on the decayed values
//! (50 ms and 5·RC, dt = 0.1 ms).

use crate::common::*;

#[test]
fn first_output_point_shows_the_precharged_state() {
    // capacitor
    let mut m = B::new("RC discharge", "");
    let c = m.add("el_capacitor", "C1", 0.0, 0.0, &[("c", n(1e-3)), ("ic", n(5.0))]);
    let r = m.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(10.0))]);
    let g = m.add("el_ground", "GND", 75.0, 120.0, &[]);
    m.con(c, "p", r, "p");
    m.con(r, "n", g, "p");
    m.con(c, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.05;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    let res = run(&p, 0);
    assert!(
        rel(channel(&res, "R1", "current")[0], 0.5) < 1e-4,
        "R current at t = 0: {}",
        channel(&res, "R1", "current")[0]
    );
    assert!(
        rel(channel(&res, "C1", "voltage")[0], 5.0) < 1e-4,
        "C voltage at t = 0: {}",
        channel(&res, "C1", "voltage")[0]
    );
    assert!(
        rel(last(&res, "C1", "voltage"), 5.0 * (-5.0f64).exp()) < 0.01,
        "C voltage after 5 RC: {}",
        last(&res, "C1", "voltage")
    );

    // inductor
    let mut m = B::new("LR decay", "");
    let l = m.add("el_inductor", "L1", 0.0, 0.0, &[("l", n(0.1)), ("r", n(0.0)), ("ic", n(2.0))]);
    let r = m.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(5.0))]);
    let g = m.add("el_ground", "GND", 75.0, 120.0, &[]);
    m.con(l, "p", g, "p");
    m.con(l, "n", r, "p");
    m.con(r, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    let res = run(&p, 0);
    assert!(
        rel(channel(&res, "R1", "current")[0], 2.0) < 1e-4,
        "R current at t = 0: {}",
        channel(&res, "R1", "current")[0]
    );
    assert!(
        rel(channel(&res, "R1", "voltage")[0], 10.0) < 1e-4,
        "R voltage at t = 0: {}",
        channel(&res, "R1", "voltage")[0]
    );
    let t_end = *res.time.last().unwrap();
    assert!(
        rel(last(&res, "L1", "current"), 2.0 * (-t_end * 5.0 / 0.1).exp()) < 0.01,
        "L current at {t_end} s: {}",
        last(&res, "L1", "current")
    );

    // buck converter example
    let res = run(&demo_id("el_buck"), 0);
    assert!(
        rel(channel(&res, "Iout", "current")[0], 11.8 / 2.4) < 1e-4,
        "load current at t = 0: {}",
        channel(&res, "Iout", "current")[0]
    );
    assert!(
        rel(channel(&res, "C1", "voltage")[0], 11.8) < 1e-4,
        "C1 voltage at t = 0: {}",
        channel(&res, "C1", "voltage")[0]
    );
    assert!(
        rel(channel(&res, "L1", "current")[0], 5.0) < 1e-3,
        "L1 current at t = 0: {}",
        channel(&res, "L1", "current")[0]
    );
}
