//! Shockley diode (I_s = 1 pA, n = 1, V_T at 25 °C as in the engine) behind 100 Ω, driven by a staircase of source
//! voltages 1, 10, 3, 30, 0.5 V with 0.1 ms edges. Each edge asks the Newton iteration for a junction voltage step of
//! many V_T, which the voltage limiter must compress (ngspice `pnjlim`: V_old + V_T·ln(1 + ΔV/V_T), always forward for
//! a forward step; the old `2 + ln(arg − 2)` form kicked the junction backwards for 2 V_T < ΔV < 2.135 V_T).
//! After every plateau the diode voltage solves (V − V_d)/R = I_s·(exp(V_d/V_T) − 1) (bisection here). Tolerances: 1 µV on
//! the voltage (the Newton tolerance of the engine, reltol 1e-6) and 1e-4 relative + 1 nA on the current. The run must
//! also report no step without full convergence.

use crate::common::*;

fn solve_vd(v: f64) -> f64 {
    let (is, nvt, r) = (1e-12, omp::circuit::semi::thermal_voltage(25.0), 100.0);
    let (mut lo, mut hi) = (0.0, v);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if (v - m) / r - is * ((m / nvt).exp() - 1.0) > 0.0 {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn shockley_diode_follows_the_exponential_through_voltage_steps() {
    let levels = [(0.1, 1.0), (0.2, 10.0), (0.3, 3.0), (0.4, 30.0), (0.5, 0.5)];
    let mut pts = vec![[0.0, 0.0]];
    for &(t, v) in &levels {
        let prev = pts.last().unwrap()[1];
        pts.push([t - 1e-4, prev]);
        pts.push([t, v]);
    }
    pts.push([0.6, 0.5]);
    let mut m = B::new("Shockley staircase", "");
    let v = m.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts }))]);
    let r = m.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(100.0))]);
    let d = m.add("el_diode", "D1", 300.0, 0.0, &[("mode", ch("Shockley (exponential)"))]);
    let g = m.add("el_ground", "GND", 150.0, 150.0, &[]);
    m.con(v, "p", r, "p");
    m.con(r, "n", d, "p");
    m.con(d, "n", g, "p");
    m.con(v, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.6;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    let res = run(&p, 0);
    let (vd, id) = (channel(&res, "D1", "voltage"), channel(&res, "D1", "current"));
    // end of each plateau (the staircase is at the next level 0.1 ms later)
    for &(t_end, v_src) in &[(0.199, 1.0), (0.299, 10.0), (0.399, 3.0), (0.499, 30.0), (0.599, 0.5)] {
        let k = res.time.iter().position(|t| *t >= t_end - 1e-9).unwrap();
        let vx = solve_vd(v_src);
        let ix = (v_src - vx) / 100.0;
        assert!((vd[k] - vx).abs() < 1e-6, "V = {v_src} V: diode voltage {} vs {vx}", vd[k]);
        assert!((id[k] - ix).abs() < 1e-4 * ix + 1e-9, "V = {v_src} V: diode current {} vs {ix}", id[k]);
    }
    assert!(!res.log.iter().any(|l| l.contains("without full convergence")), "unconverged steps: {:?}", res.log);
}
