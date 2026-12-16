//! Mass balance and flow split of two parallel orifices fed by a flow source.
//!
//! 100 L/min enter a junction that feeds two orifices (Cd = 0.65, 10 mm and 15 mm) to a tank. The same pressure
//! drop acts on both, so Q1/Q2 = A1/A2 = (10/15)^2 = 0.4444 and Q1 + Q2 = 100 L/min (mass conservation at the
//! junction); the pressure drop is dp = rho (Q/(Cd (A1 + A2)))^2 / 2.

use crate::common::*;

#[test]
fn parallel_orifices_mass_balance() {
    let mut b = B::new("parallel", "flow split");
    let src = b.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: 100.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let j = b.add("hyd_junction", "Split", 150.0, 0.0, &[]);
    let o1 = b.add("hyd_orifice", "O1", 350.0, -80.0, &[("d", n(10.0)), ("cd", n(0.65))]);
    let o2 = b.add("hyd_orifice", "O2", 350.0, 80.0, &[("d", n(15.0)), ("cd", n(0.65))]);
    let tank = b.add("hyd_tank", "Tank", 550.0, 0.0, &[("T0", n(293.15))]);
    b.con(src, "node", j, "node");
    b.con(j, "node", o1, "in");
    b.con(j, "node", o2, "in");
    b.con(o1, "out", tank, "node");
    b.con(o2, "out", tank, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.2;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let (q1, q2) = (last(&r, "O1", "flow"), last(&r, "O2", "flow"));
    // volume flows at the density of each branch (mean of its end pressures) against the source at the density of the
    // junction: the compressibility of water (1/B = 4.5e-10 1/Pa) and about 1 bar between the junction and the branch
    // mean pressure give differences of a few 1e-5; mass is conserved to the solver residual
    assert!(rel(q1 + q2, 100.0) < 1e-4, "sum of the flows {} L/min", q1 + q2);
    let ratio = (10.0_f64 / 15.0).powi(2);
    // every quadratic law carries a small linear term (rho0 c Q_REG Q, Q_REG = 2e-6 m3/s = 0.12 L/min) that keeps the
    // Jacobian finite at zero flow; it adds Q_REG/Q to the drop (4e-6/5e-4 = 4e-3 of the small orifice, 2e-3 of the
    // large one) and moves the split by Q_REG/2 (1/Q1 - 1/Q2) = 1.1e-3, so the tolerance is 2e-3
    assert!(rel(q1 / q2, ratio) < 2e-3, "split {} vs {ratio}", q1 / q2);
    let a = std::f64::consts::PI / 4.0 * (0.01_f64.powi(2) + 0.015_f64.powi(2));
    let q = 100.0 / 60000.0;
    let dp = 998.2 * (q / (0.65 * a)).powi(2) / 2.0;
    let dp_model = last(&r, "O1", "pressure drop");
    assert!(rel(dp_model, dp) < 0.01, "dp {dp_model} Pa vs {dp} Pa");
    assert!(rel(dp_model, last(&r, "O2", "pressure drop")) < 1e-6, "equal pressure drop");
}
