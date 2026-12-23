//! Single-phase diode bridge (piecewise-linear diodes V_f, r_d) on a sine source V_m:
//! * resistive load R: two diodes conduct while |v_s| > 2·V_f, v_out = R·(|v_s| − 2·V_f)/(R + 2·r_d), so
//!   V_avg = R/(R + 2·r_d)·(2/π)·[V_m·cos θ0 − V_f·(π − 2·θ0)], θ0 = asin(2·V_f/V_m);
//! * with a large capacitor C: V_dc ≈ V_m − 2·V_f − ΔV/2 with the ripple ΔV ≈ I/(2·f·C), I = V_dc/R.

use crate::common::*;

fn bridge(c: f64) -> Project {
    let mut b = B::new("bridge", "");
    let v = b.add("el_vsource", "Vac", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(325.3)), ("freq", n(50.0))]);
    let spec = [("preset", ch("Custom")), ("vf", n(0.9)), ("rd", n(0.02)), ("thermal", Value::Bool(false))];
    let d: Vec<u32> = (1..=4).map(|k| b.add("el_diode", &format!("D{k}"), 0.0, 0.0, &spec)).collect();
    let r = b.add("el_resistor", "Rload", 0.0, 0.0, &[("r", n(100.0))]);
    let vm = b.add("el_voltmeter", "Vout", 0.0, 0.0, &[]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    b.con(v, "p", d[0], "p");
    b.con(v, "p", d[1], "n");
    b.con(v, "n", d[2], "p");
    b.con(v, "n", d[3], "n");
    b.con(d[0], "n", r, "p");
    b.con(d[2], "n", r, "p");
    b.con(d[1], "p", g, "p");
    b.con(d[3], "p", g, "p");
    b.con(r, "n", g, "p");
    b.con(vm, "p", r, "p");
    b.con(vm, "n", g, "p");
    if c > 0.0 {
        let cap = b.add("el_capacitor", "C1", 0.0, 0.0, &[("c", n(c))]);
        b.con(cap, "p", r, "p");
        b.con(cap, "n", g, "p");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.2;
    p.study.dt = 5e-5;
    p.study.out_dt = 1e-3;
    p
}

/// Mean of v_out over [t1, t_end] from the running mean (trapezoidal integral of the solver steps).
fn mean_over(r: &CaseResult, t1: f64) -> f64 {
    let m = channel(r, "Vout", "mean (running)");
    let k = r.time.iter().position(|t| *t >= t1 - 1e-9).unwrap();
    let (t_a, t_b) = (r.time[k], *r.time.last().unwrap());
    (m.last().unwrap() * t_b - m[k] * t_a) / (t_b - t_a)
}

#[test]
fn bridge_rectifier_average_voltage() {
    let (vm, vf, rd, rl) = (325.3f64, 0.9, 0.02, 100.0);
    let th0 = (2.0 * vf / vm).asin();
    let exact =
        rl / (rl + 2.0 * rd) * 2.0 / std::f64::consts::PI * (vm * th0.cos() - vf * (std::f64::consts::PI - 2.0 * th0));
    let r = run(&bridge(0.0), 0);
    let avg = mean_over(&r, 0.1);
    println!("resistive load: {avg} V vs {exact} V");
    assert_rel_below(avg, exact, 3e-3, "resistive-load average output voltage");
    // capacitor filter
    let r = run(&bridge(10e-3), 0);
    let avg = mean_over(&r, 0.1);
    let mut vdc = vm - 2.0 * vf;
    for _ in 0..5 {
        vdc = vm - 2.0 * vf - 0.5 * (vdc / rl) / (2.0 * 50.0 * 10e-3);
    }
    println!("10 mF filter: {avg} V vs {vdc} V");
    assert_rel_below(avg, vdc, 0.01, "filtered average output voltage");
}
