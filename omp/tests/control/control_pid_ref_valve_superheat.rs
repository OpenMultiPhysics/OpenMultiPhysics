//! Superheat control of the expansion valve by a PID Controller (ctl_pid → ref_valve opening, dynamic loop): with the
//! compressor at constant speed and both secondary sides at constant temperature, the controller measures the
//! outlet superheat of the evaporator and sets the valve opening (reverse action: a larger opening lowers the
//! superheat). The superheat settles on a setpoint other than the valve's own (5 K) with zero steady-state error,
//! the valve follows the command through its actuator lag, and the mass flow is the one of the opening
//! (ṁ = C_d·A·√(2ρΔp), so a smaller opening than the design one gives a smaller flow).

use crate::common::*;

fn loop_model(sp: f64) -> Project {
    let mut b = B::new("PID superheat", "");
    // secondary sides held at constant temperature by large thermal masses: C = 1e8 J/K drifts by < 0.03 K over the run
    // at ≈ 1.5 kW
    let out = b.add("th_mass", "Outdoor", 0.0, 0.0, &[("c", n(1e8)), ("T0", n(308.15))]);
    let cold = b.add("th_mass", "Cold", 450.0, 0.0, &[("c", n(1e8)), ("T0", n(283.15))]);
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        300.0,
        120.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(25.0)),
            ("eta_is", n(0.65)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 2500.0 })),
            ("tau", n(1.0)),
            ("start", ch("Running (steady cycle at t = 0)")),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        450.0,
        240.0,
        &[("ua", n(400.0)), ("ua1", n(0.45)), ("vol", n(0.6)), ("flow", n(0.5)), ("cp", n(1006.0))],
    );
    let rec = b.add("ref_receiver", "Receiver", 600.0, 240.0, &[]);
    let txv = b.add(
        "ref_valve",
        "TXV",
        750.0,
        120.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        600.0,
        120.0,
        &[("ua", n(300.0)), ("ua1", n(0.4)), ("vol", n(0.5)), ("flow", n(0.15)), ("cp", n(1006.0))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(cond, "heat", out, "node");
    b.con(evap, "heat", cold, "node");
    b.add(
        "ctl_pid",
        "SuperheatPID",
        750.0,
        0.0,
        &[
            ("meas", Value::Text("Evaporator | outlet superheat".into())),
            ("sp", f(FnSpec::Const { v: sp })),
            ("target", Value::Text("TXV | opening".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(0.03)),
            ("ki", n(0.0005)),
            ("bias", n(1.0)),
            ("u_min", n(0.1)),
            ("u_max", n(3.0)),
        ],
    );
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1800.0;
    p.study.dt = 2.0;
    p.study.out_dt = 10.0;
    p
}

#[test]
fn pid_valve_opening_settles_the_superheat_on_its_setpoint() {
    let sp = 9.0;
    let r = run(&loop_model(sp), 0);
    let sh = channel(&r, "Evaporator", "outlet superheat");
    let k = sh.len() - 1;
    assert!((sh[k] - sp).abs() < 0.1, "superheat {} K vs setpoint {sp} K", sh[k]);
    // settled: no drift over the last ten minutes
    let k10 = r.time.iter().position(|t| *t >= r.time[k] - 600.0).unwrap();
    let (lo, hi) = sh[k10..].iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    assert!(hi - lo < 0.2, "superheat still moves between {lo} and {hi} K");
    // zero error at the end, output inside the limits, valve at the command
    assert!(last(&r, "SuperheatPID", "error").abs() < 0.1);
    let u = last(&r, "SuperheatPID", "output");
    assert!((0.1..=3.0).contains(&u), "output {u}");
    let open = last(&r, "TXV", "opening");
    assert!((open - u).abs() < 0.01, "valve opening {open} vs command {u}");
    // the higher superheat is reached with a smaller opening than the design one: less flow than at t = 0
    assert!(u < 1.0, "opening {u}");
    let md = channel(&r, "Compressor", "mass flow");
    assert!(md[k] < md[0], "mass flow {} kg/s vs {} kg/s at the start", md[k], md[0]);
}
