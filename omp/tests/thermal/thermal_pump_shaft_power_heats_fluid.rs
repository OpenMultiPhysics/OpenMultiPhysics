//! Shaft-driven pump (affinity laws): the shaft power the pump takes from its rotating inertia ends up as heat in the
//! fluid (fraction heat_frac), and the load torque times the speed is the shaft power.
//!
//! A shaft of inertia J = 1000 kg·m² spins at the rated speed 3000 rpm (ω_r = 314.16 rad/s) and drives a pump (6 L/min,
//! P_rated = 60 W, ρ = 1000 kg/m³, c_p = 4000 J/(kg·K), ṁ·c_p = G = 400 W/K) between a 300 K inlet, a coolant volume M
//! (C = 500 J/K) and a 300 K drain (a Coolant Flow following the pump). The inertia is so large that the speed changes
//! by only 1.2e-5 over the 20 s run (Δω = P/(J·ω)·t).
//! * Fluid heating: with heat_frac = 0.6 the stream carries 0.6·60 W = 36 W into M: T = 300 + 36/400 = 300.09 K
//!   (time constant C/G = 1.25 s, 16 of them elapse); with heat_frac = 0 the volume stays at 300 K. Tolerance 1e-3 of the
//!   0.09 K rise (the speed drop changes P·s³/(G·s) by 2.4e-5).
//! * Shaft energy: ½·J·(ω0² − ω_end²) equals the integral of the pump power Σ P_i·dt (P = P_rated·(ω/ω_r)³, held
//!   over each step) to 2e-3 (a one step misalignment of the output samples is 1/1000 of the run).
//! * |load torque|·ω = shaft power (exact identity of the affinity laws: P_r·s²/ω_r · s·ω_r = P_r·s³), 1e-9.

use crate::common::*;

fn pump_model(frac: f64) -> Project {
    let w_r = 3000.0 * std::f64::consts::PI / 30.0;
    let mut b = B::new("pump heating", "");
    let sh = b.add("shaft", "Spindle", 300.0, 240.0, &[("inertia", n(1000.0)), ("speed0", n(w_r))]);
    let inlet = b.add("th_temperature", "Inlet", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let pump = b.add(
        "th_pump",
        "Pump",
        150.0,
        0.0,
        &[
            ("q", n(6.0)),
            ("n_rated", n(3000.0)),
            ("p_rated", n(60.0)),
            ("heat_frac", n(frac)),
            ("rho", n(1000.0)),
            ("cp", n(4000.0)),
        ],
    );
    let m = b.add("th_mass", "M", 300.0, 0.0, &[("c", n(500.0)), ("T0", n(300.0))]);
    let ret = b.add("th_flow", "Return", 450.0, 0.0, &[("same_as", Value::Text("Pump".into()))]);
    let drain = b.add("th_temperature", "Drain", 600.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(pump, "shaft", sh, "shaft");
    b.con(pump, "in", inlet, "node");
    b.con(pump, "out", m, "node");
    b.con(ret, "in", m, "node");
    b.con(ret, "out", drain, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 20.0;
    p.study.dt = 0.02;
    p.study.out_dt = 0.02;
    p
}

#[test]
fn thermal_pump_shaft_power_heats_fluid() {
    let (j, w_r) = (1000.0, 3000.0 * std::f64::consts::PI / 30.0);
    let p = pump_model(0.6);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let t_end = last(&r, "M", "temperature");
    assert!(rel(t_end - 300.0, 0.09) < 1e-3, "M = {t_end} K vs 300.09 K");
    assert!(rel(last(&r, "Pump", "flow rate"), 6.0) < 1e-3, "flow rate {}", last(&r, "Pump", "flow rate"));
    // shaft energy against the integrated pump power
    let w = channel(&r, "Spindle", "speed");
    let pw = channel(&r, "Pump", "shaft power");
    let ke = 0.5 * j * (w[0] * w[0] - w.last().unwrap() * w.last().unwrap());
    let e_pump: f64 = (1..r.time.len()).map(|i| pw[i] * (r.time[i] - r.time[i - 1])).sum();
    assert!((w[0] - w_r).abs() < 1e-9 * w_r, "initial speed {} rad/s", w[0]);
    assert!(rel(e_pump, 60.0 * 20.0) < 1e-3, "pump energy {e_pump} J vs 1200 J");
    assert!(rel(ke, e_pump) < 2e-3, "shaft lost {ke} J, pump took {e_pump} J");
    // torque · speed = power
    let tq = last(&r, "Pump", "load torque");
    let om = last(&r, "Pump", "speed") * std::f64::consts::PI / 30.0;
    assert!(
        rel(tq.abs() * om, last(&r, "Pump", "shaft power")) < 1e-9,
        "torque {tq} N·m · {om} rad/s vs power {} W",
        last(&r, "Pump", "shaft power")
    );
    // no fluid heating without heat_frac
    let r0 = run(&pump_model(0.0), 0);
    assert!(
        (last(&r0, "M", "temperature") - 300.0).abs() < 1e-6,
        "heat_frac = 0: M = {} K",
        last(&r0, "M", "temperature")
    );
}
