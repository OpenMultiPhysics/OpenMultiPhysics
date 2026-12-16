//! Quasi-steady shaft-driven compressor spinning up through 150–300 rpm: the pumping starts smoothly.
//!
//! A shaft driven at 6 rpm/s by a speed motor (0 to 600 rpm in 100 s, steps of 0.1 s) loads an R-134a quasi-steady
//! cycle with fixed secondary streams (condenser air 300 K, evaporator air 280 K), so the cycle depends on the speed
//! only. Below 300 rpm the cycle is solved at 300 rpm and its mass flow, shaft power and heat duties are scaled by
//! the smoothstep s(x) = x²(3 − 2x), x = (n − 150)/150, which is 0 at 150 rpm (idle) and 1 at 300 rpm; the torque is
//! the scaled power over the real speed. The old hard cutoff jumped from zero to the full 300 rpm flow in one step.
//! * ṁ(n)/ṁ(300), P(n)/P(300) and Q_evap(n)/Q_evap(300) follow s(x) within 2e-3 (the cycle solve is converged to
//!   about 2e-4 relative; ṁ(300) is the value at the sample whose speed is 300 rpm);
//! * the torque times the speed is the shaft power to round-off;
//! * no step between samples changes ṁ, P or the cooling capacity by more than 1 % of its 300 rpm value (the
//!   steepest slope of s is 1.5/150 per rpm, i.e. 0.6 % per 0.6 rpm step; above 300 rpm the flow is proportional to
//!   the speed, 0.2 % per step), and the torque by no more than 1.5 % of its value at 300 rpm.

use crate::common::*;

#[test]
fn compressor_flow_ramps_smoothly_through_150_to_300_rpm() {
    let mut b = B::new("compressor spin-up", "");
    let spin = b.add(
        "motor_speed",
        "Spin",
        0.0,
        0.0,
        &[("speed", f(FnSpec::Table { pts: vec![[0.0, 0.0], [100.0, 600.0 * std::f64::consts::PI / 30.0]] }))],
    );
    let shaft = b.add("shaft", "Crank", 150.0, 0.0, &[("inertia", n(2.5e-3))]);
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        300.0,
        0.0,
        &[
            ("fluid", ch("R-134a (Tillner-Roth EOS)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(24.0)),
            ("eta_is", n(0.68)),
            ("clearance", n(0.02)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3500.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        500.0,
        0.0,
        &[
            ("ua", n(350.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.6)),
            ("flow", n(0.6)),
            ("cp", n(1006.0)),
            ("T_in", f(FnSpec::Const { v: 300.0 })),
        ],
    );
    let rec = b.add("ref_receiver", "Receiver", 700.0, 0.0, &[]);
    let txv = b.add(
        "ref_valve",
        "TXV",
        700.0,
        200.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        500.0,
        200.0,
        &[
            ("ua", n(200.0)),
            ("ua1", n(0.4)),
            ("vol", n(0.5)),
            ("flow", n(0.12)),
            ("cp", n(1006.0)),
            ("T_in", f(FnSpec::Const { v: 280.0 })),
        ],
    );
    b.con(spin, "out", shaft, "shaft");
    b.con(comp, "shaft", shaft, "shaft");
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 100.0;
    s.dt = 0.1;
    s.out_dt = 0.1;
    let r = run(&b.p, 0);
    let (rpm, m, pw, tq, qc) = (
        channel(&r, "Compressor", "speed"),
        channel(&r, "Compressor", "mass flow"),
        channel(&r, "Compressor", "shaft power"),
        channel(&r, "Compressor", "torque"),
        channel(&r, "Compressor", "cooling capacity"),
    );
    // the sample at 300 rpm
    let i3 =
        (0..rpm.len()).min_by(|&a, &c| (rpm[a] - 300.0).abs().partial_cmp(&(rpm[c] - 300.0).abs()).unwrap()).unwrap();
    assert!((rpm[i3] - 300.0).abs() < 0.5, "no sample near 300 rpm: {}", rpm[i3]);
    let (m3, p3, q3, t3) = (m[i3], pw[i3], qc[i3], tq[i3]);
    assert!(m3 > 0.0 && p3 > 0.0 && q3 > 0.0, "cycle not pumping at 300 rpm: ṁ {m3}, P {p3}, Q {q3}");
    let mut n_ramp = 0;
    for k in 0..rpm.len() {
        if rpm[k] > 150.0 && rpm[k] < 300.0 {
            let x = (rpm[k] - 150.0) / 150.0;
            let sm = x * x * (3.0 - 2.0 * x);
            assert!((m[k] / m3 - sm).abs() < 2e-3, "{} rpm: ṁ ratio {} vs smoothstep {sm}", rpm[k], m[k] / m3);
            assert!((pw[k] / p3 - sm).abs() < 2e-3, "{} rpm: P ratio {} vs smoothstep {sm}", rpm[k], pw[k] / p3);
            assert!((qc[k] / q3 - sm).abs() < 2e-3, "{} rpm: Q ratio {} vs smoothstep {sm}", rpm[k], qc[k] / q3);
            let w = rpm[k] * std::f64::consts::PI / 30.0;
            assert!((tq[k] * w - pw[k]).abs() < 1e-9 * p3, "{} rpm: torque·ω {} vs P {}", rpm[k], tq[k] * w, pw[k]);
            n_ramp += 1;
        }
        if k > 0 {
            assert!((m[k] - m[k - 1]).abs() < 0.01 * m3, "t = {}: ṁ jumps {} -> {}", r.time[k], m[k - 1], m[k]);
            assert!((pw[k] - pw[k - 1]).abs() < 0.01 * p3, "t = {}: P jumps {} -> {}", r.time[k], pw[k - 1], pw[k]);
            assert!((qc[k] - qc[k - 1]).abs() < 0.01 * q3, "t = {}: Q jumps {} -> {}", r.time[k], qc[k - 1], qc[k]);
            assert!(
                (tq[k] - tq[k - 1]).abs() < 0.015 * t3,
                "t = {}: torque jumps {} -> {}",
                r.time[k],
                tq[k - 1],
                tq[k]
            );
        }
    }
    assert!(n_ramp > 200, "only {n_ramp} samples between 150 and 300 rpm");
}
