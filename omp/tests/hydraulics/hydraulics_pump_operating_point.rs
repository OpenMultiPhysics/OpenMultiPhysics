//! Operating point of a pump on an orifice line: the intersection of the pump curve with the system curve.
//!
//! Pump curve at the rated speed: H = H0 (1 - (Q/Qmax)^2), H0 = 20 m, Qmax = 90 L/min. System: orifice of 10 mm
//! diameter, Cd = 0.65: dp = rho Q^2 / (2 (Cd A)^2). rho g H = dp gives
//!   Q^2 = g H0 / (1/(2 (Cd A)^2) + g H0/Qmax^2),
//! independent of the density. A second run at 2000 rpm follows the affinity laws: H0 and Qmax scale with n^2 and n,
//! so the operating flow scales with n (the quadratic system curve passes through the scaled points).

use crate::common::*;

fn run_at(rpm: f64) -> (f64, f64) {
    let mut b = B::new("pump", "operating point");
    let up = b.add(
        "hyd_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let pump = b.add(
        "hyd_pump",
        "Pump",
        200.0,
        0.0,
        &[("speed", f(FnSpec::Const { v: rpm })), ("n_rated", n(3000.0)), ("h0", n(20.0)), ("q_max", n(90.0))],
    );
    let ori = b.add("hyd_orifice", "Orifice", 400.0, 0.0, &[("d", n(10.0)), ("cd", n(0.65))]);
    let dn = b.add(
        "hyd_ambient",
        "Return",
        600.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(up, "node", pump, "in");
    b.con(pump, "out", ori, "in");
    b.con(ori, "out", dn, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    (last(&r, "Pump", "flow"), last(&r, "Pump", "head"))
}

#[test]
fn pump_operating_point() {
    let g = 9.80665;
    let cda = 0.65 * std::f64::consts::PI / 4.0 * 0.01_f64.powi(2);
    for &(rpm, label) in &[(3000.0, "rated"), (2000.0, "affinity")] {
        let s = rpm / 3000.0;
        let (h0, qmax) = (20.0 * s * s, 90.0 / 60000.0 * s);
        let q2 = g * h0 / (1.0 / (2.0 * cda * cda) + g * h0 / (qmax * qmax));
        let q = q2.sqrt() * 60000.0;
        let head = h0 * (1.0 - q2 / (qmax * qmax));
        let (qm, hm) = run_at(rpm);
        assert!(rel(qm, q) < 0.005, "{label}: flow {qm} L/min vs {q} L/min");
        assert!(rel(hm, head) < 0.005, "{label}: head {hm} m vs {head} m");
    }
}
