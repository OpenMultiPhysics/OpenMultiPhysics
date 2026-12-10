//! Cam torque and power balance over complete cam cycles (valve at rest on the base circle at
//! both endpoints):
//! 1. Damped OHV pushrod train (`vt_ohv_pushrod`, t_end = 0.24 s, 1000..1240 rpm, 3 full lifts):
//!    the spring work (~37.9 J moved back and forth) is returned to the camshaft, leaving strictly
//!    positive net work equal to the energy dissipated in the train (~0.342 J, +0.90% of absolute
//!    work), bounded below by the spring viscous dissipation integral c_s * int v_valve^2 dt
//!    (~0.306 J for c_s = 2.5 N*s/m; remaining ~0.037 J from structural and seat damping).
//! 2. Conservative (zero-damping) variant of the same train: net camshaft work closes to zero
//!    within 0.5% of absolute work (~0.10% numerical quadrature / contact-step residual).

use crate::common::*;

fn cam_cycle_work(r: &CaseResult) -> (f64, f64, f64) {
    let t = &r.time;
    let tq = channel(r, "Cam", "load torque on the shaft");
    let rpm = channel(r, "Cam", "speed");
    let lift = channel(r, "Valve", "lift");
    let vel = channel(r, "Valve", "velocity");
    let i0 = (0..t.len()).find(|&i| t[i] >= 0.05 && lift[i].abs() < 0.01).unwrap();
    let i1 = (0..t.len()).rev().find(|&i| lift[i].abs() < 0.01).unwrap();
    let (mut net, mut abs_w, mut v2_int) = (0.0, 0.0, 0.0);
    for i in i0..i1 {
        let pa = tq[i] * rpm[i] * std::f64::consts::PI / 30.0;
        let pb = tq[i + 1] * rpm[i + 1] * std::f64::consts::PI / 30.0;
        let dt = t[i + 1] - t[i];
        net += 0.5 * (pa + pb) * dt;
        abs_w += 0.5 * (pa.abs() + pb.abs()) * dt;
        v2_int += 0.5 * (vel[i] * vel[i] + vel[i + 1] * vel[i + 1]) * dt;
    }
    (net, abs_w, v2_int)
}

#[test]
fn spring_work_is_returned_to_the_camshaft() {
    let mut p = demo_id("vt_ohv_pushrod");
    // clean speed range (1000 to 1240 rpm), resolve the torque of every lift
    p.study.t_end = 0.24;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);
    let (net, abs_w, v2_int) = cam_cycle_work(&r);
    let spring_damp = 2.5 * v2_int; // Spring damping c = 2.5 N*s/m
    assert!(abs_w > 10.0, "absolute cam work {abs_w:.3} J");
    // Passive damped train: strictly positive net dissipation (>= spring viscous loss alone, < 2% of work moved)
    assert!(net > 0.0, "damped train cannot generate net work: net = {net:.6} J");
    assert!(
        net >= 0.95 * spring_damp,
        "net cam work {net:.4} J must be at least spring viscous dissipation {spring_damp:.4} J"
    );
    assert!(
        net < 0.02 * abs_w,
        "net cam work {net:.4} J exceeds 2% of absolute work {abs_w:.4} J moved"
    );

    // Conservative (zero-damping) variant: net camshaft work over complete lift cycles closes to ~0
    let mut p_cons = p.clone();
    for c in &mut p_cons.components {
        for key in ["damping", "zeta", "seat_zeta"] {
            if c.params.contains_key(key) {
                c.params.insert(key.into(), n(0.0));
            }
        }
    }
    let r_cons = run(&p_cons, 0);
    let (net_c, abs_c, _) = cam_cycle_work(&r_cons);
    assert!(abs_c > 10.0, "conservative absolute cam work {abs_c:.3} J");
    assert!(
        net_c.abs() < 5e-3 * abs_c,
        "conservative net cam work {net_c:.5} J vs {abs_c:.3} J moved (limit 0.5%)"
    );
}
