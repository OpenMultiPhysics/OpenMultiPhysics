//! Lossless LC tank (L = 1 mH, C = 10 µF, f0 = 1592 Hz) started with 10 V on the capacitor: the energy
//! ½·C·v² + ½·L·i² = 0.5 mJ is exchanged between C and L at 2·f0. The trapezoidal rule conserves it exactly
//! (A-stable, no numerical damping); the default TR-BDF2 (L-stable) damps it only slightly at 50 steps per
//! period. The frequency matches f0 for both.

mod common;
use common::*;
use omp::model::CircuitMethod;

fn tank(method: CircuitMethod) -> CaseResult {
    let mut b = B::new("lc", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let l = b.add("el_inductor", "L1", 0.0, 0.0, &[("l", n(1e-3))]);
    let c = b.add("el_capacitor", "C1", 0.0, 0.0, &[("c", n(1e-5)), ("ic", n(10.0))]);
    b.con(l, "p", c, "p");
    b.con(l, "n", g, "p");
    b.con(c, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    let f0 = 1.0 / (2.0 * std::f64::consts::PI * (1e-3f64 * 1e-5).sqrt());
    p.study.t_end = 100.0 / f0;
    p.study.dt = 1.0 / (50.0 * f0);
    p.study.out_dt = p.study.dt;
    p.study.circuit.method = method;
    p.study.circuit.step = p.study.dt;
    run(&p, 0)
}

#[test]
fn lc_tank_energy_and_frequency() {
    let f0 = 1.0 / (2.0 * std::f64::consts::PI * (1e-3f64 * 1e-5).sqrt());
    for (m, tol) in [(CircuitMethod::Trapezoidal, 1e-4), (CircuitMethod::TrBdf2, 0.05)] {
        let r = tank(m);
        let (ec, el) = (channel(&r, "C1", "energy"), channel(&r, "L1", "energy"));
        let e: Vec<f64> = ec.iter().zip(&el).map(|(a, b)| a + b).collect();
        let e0 = 0.5 * 1e-5 * 100.0;
        let drift = (e.last().unwrap() - e0).abs() / e0;
        let per = period(&r.time, &channel(&r, "C1", "voltage"), 0.0);
        println!("{m:?}: energy drift over 100 periods {drift}, frequency {} Hz vs {f0}", 1.0 / per);
        assert!(drift < tol, "{m:?}: energy drift {drift}");
        assert!(rel(1.0 / per, f0) < 2e-3, "{m:?}: frequency {}", 1.0 / per);
    }
}
