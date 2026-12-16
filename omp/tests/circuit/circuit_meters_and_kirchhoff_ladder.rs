//! Voltmeter and ammeter readings against the node quantities of a resistive ladder, Kirchhoff's laws and Tellegen's
//! theorem, then the running RMS / mean / average-power channels of the meters on a sine.
//! * DC ladder: V1 = 12 V, series ammeter, R1 = 100 Ω to node A, R2 = 200 Ω and R3 = 300 Ω from A to ground.
//!   R2‖R3 = 120 Ω, I = 12/220 = 54.545 mA, v_A = I·120 = 6.5455 V, across R1 5.4545 V, I2 = 32.727 mA, I3 = 21.818 mA.
//!   The ammeter reads I and reports V1·I = 0.6545 W (its power channel is v(p)·i with respect to ground); KCL at A:
//!   I1 = I2 + I3; KVL: v(V1) = v(R1) + v(A); Tellegen: the source power 12·I equals the sum of the resistor powers.
//!   Tolerance 1e-6 relative (linear network, exact solve); the average power is the running mean of an integrated channel
//!   (trapezoid over 1000 steps with the first sample at 0 W): 2e-3.
//! * Sine ladder: V = 10·sin(2π·50 t) on R_A = 1 kΩ + R_B = 3 kΩ, run over 5 periods (0.1 s): the voltage across R_B is
//!   7.5·sin, RMS 7.5/√2 = 5.3033 V, mean 0; the series current 2.5 mA·sin, RMS 1.7678 mA; the ammeter average power is
//!   I_rms²·(R_A + R_B) = 12.5 mW. Tolerance 1e-3 relative (trapezoid of the squared signal at 200 steps per period
//!   over a whole number of periods), 1e-3 of the amplitude for the mean.

use crate::common::*;

#[test]
fn dc_ladder_meters_kirchhoff_and_tellegen() {
    let mut m = B::new("ladder", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(12.0))]);
    let ia = m.add("el_ammeter", "Ia", 100.0, 0.0, &[]);
    let r1 = m.add("el_resistor", "R1", 200.0, 0.0, &[("r", n(100.0))]);
    let r2 = m.add("el_resistor", "R2", 300.0, 0.0, &[("r", n(200.0))]);
    let r3 = m.add("el_resistor", "R3", 300.0, 100.0, &[("r", n(300.0))]);
    let va = m.add("el_voltmeter", "Va", 400.0, 0.0, &[]);
    let vr = m.add("el_voltmeter", "Vr1", 400.0, 100.0, &[]);
    m.con(v1, "p", ia, "p");
    m.con(ia, "n", r1, "p");
    m.con(r1, "n", r2, "p");
    m.con(r1, "n", r3, "p");
    m.con(r2, "n", g, "p");
    m.con(r3, "n", g, "p");
    m.con(v1, "n", g, "p");
    m.con(va, "p", r1, "n");
    m.con(va, "n", g, "p");
    m.con(vr, "p", r1, "p");
    m.con(vr, "n", r1, "n");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);

    let i_tot = 12.0 / 220.0;
    let v_a = i_tot * 120.0;
    assert!(rel(last(&r, "Ia", "current"), i_tot) < 1e-6, "ammeter {} A vs {i_tot} A", last(&r, "Ia", "current"));
    assert!(rel(last(&r, "Va", "voltage"), v_a) < 1e-6, "voltmeter at A {} V vs {v_a} V", last(&r, "Va", "voltage"));
    assert!(
        rel(last(&r, "Vr1", "voltage"), 12.0 - v_a) < 1e-6,
        "voltmeter across R1 {} V vs {} V",
        last(&r, "Vr1", "voltage"),
        12.0 - v_a
    );
    // the meters agree with the element channels
    assert!(rel(last(&r, "Ia", "current"), last(&r, "R1", "current")) < 1e-9);
    assert!(rel(last(&r, "Vr1", "voltage"), last(&r, "R1", "voltage")) < 1e-9);
    // KCL at node A and KVL around the first mesh
    let (i1, i2, i3) = (last(&r, "R1", "current"), last(&r, "R2", "current"), last(&r, "R3", "current"));
    assert!(rel(i2, v_a / 200.0) < 1e-6 && rel(i3, v_a / 300.0) < 1e-6, "branch currents {i2} A, {i3} A");
    assert!((i1 - i2 - i3).abs() < 1e-9, "KCL at A: {i1} − {i2} − {i3} = {}", i1 - i2 - i3);
    assert!((last(&r, "V1", "voltage") - last(&r, "R1", "voltage") - last(&r, "Va", "voltage")).abs() < 1e-9, "KVL");
    assert!(rel(last(&r, "V1", "current"), i1) < 1e-9, "source current {} A vs {i1} A", last(&r, "V1", "current"));
    // Tellegen: the source delivers what the resistors dissipate
    let p_src = last(&r, "V1", "power delivered");
    let p_res: f64 = ["R1", "R2", "R3"].iter().map(|c| last(&r, c, "power")).sum();
    assert!(rel(p_src, 12.0 * i_tot) < 1e-6, "source power {p_src} W vs {} W", 12.0 * i_tot);
    assert!(rel(p_res, p_src) < 1e-6, "resistor power {p_res} W vs source {p_src} W");
    // ammeter power channels: v(p)·i with respect to ground, its running average
    assert!(rel(last(&r, "Ia", "power (V·I to ground)"), 12.0 * i_tot) < 1e-6);
    assert!(
        rel(last(&r, "Ia", "average power"), 12.0 * i_tot) < 2e-3,
        "average power {} W vs {} W",
        last(&r, "Ia", "average power"),
        12.0 * i_tot
    );
    let e = last(&r, "Ia", "energy");
    assert!(rel(e, 12.0 * i_tot * 1.0) < 2e-3, "energy {e} J vs {} J", 12.0 * i_tot);
}

#[test]
fn sine_ladder_running_rms_mean_and_average_power() {
    let (amp, ra, rb) = (10.0, 1000.0, 3000.0);
    let mut m = B::new("sine ladder", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(amp)), ("freq", n(50.0))]);
    let ia = m.add("el_ammeter", "Ia", 100.0, 0.0, &[]);
    let r_a = m.add("el_resistor", "RA", 200.0, 0.0, &[("r", n(ra))]);
    let r_b = m.add("el_resistor", "RB", 300.0, 0.0, &[("r", n(rb))]);
    let vb = m.add("el_voltmeter", "Vb", 400.0, 0.0, &[]);
    m.con(v1, "p", ia, "p");
    m.con(ia, "n", r_a, "p");
    m.con(r_a, "n", r_b, "p");
    m.con(r_b, "n", g, "p");
    m.con(v1, "n", g, "p");
    m.con(vb, "p", r_b, "p");
    m.con(vb, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);
    let s2 = std::f64::consts::SQRT_2;
    let v_b_amp = amp * rb / (ra + rb);
    let i_amp = amp / (ra + rb);
    assert!(
        rel(last(&r, "Vb", "RMS (running)"), v_b_amp / s2) < 1e-3,
        "RMS voltage {} V vs {} V",
        last(&r, "Vb", "RMS (running)"),
        v_b_amp / s2
    );
    assert!(
        last(&r, "Vb", "mean (running)").abs() < 1e-3 * v_b_amp,
        "mean voltage {} V",
        last(&r, "Vb", "mean (running)")
    );
    assert!(
        rel(last(&r, "Ia", "RMS (running)"), i_amp / s2) < 1e-3,
        "RMS current {} A vs {} A",
        last(&r, "Ia", "RMS (running)"),
        i_amp / s2
    );
    let p_ref = 0.5 * amp * i_amp;
    assert!(
        rel(last(&r, "Ia", "average power"), p_ref) < 1e-3,
        "average power {} W vs {p_ref} W",
        last(&r, "Ia", "average power")
    );
    // the instantaneous voltmeter channel is the divider output
    let vbs = channel(&r, "Vb", "voltage");
    for (t, v) in r.time.iter().zip(&vbs) {
        let exact = v_b_amp * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
        assert!((v - exact).abs() < 1e-3 * v_b_amp, "t = {t}: {v} V vs {exact} V");
    }
}
