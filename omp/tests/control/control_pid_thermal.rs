//! PI temperature control of a first-order thermal plant (thermal mass C cooled through G to the ambient,
//! heated by a Heat Flow Source driven by a PID Controller). With u = K_p·e + K_i·∫e the closed loop is
//! C·x'' + (K_p + G)·x' + K_i·x = K_i·r (x = T − T_a), x(0) = 0, x'(0) = K_p·r/C: the response follows the
//! analytical second-order solution, and the integral action removes the steady-state error (u → G·r).

use crate::common::*;

#[test]
fn pi_temperature_control_matches_second_order_response() {
    let (c, g, ta, r, kp, ki) = (1000.0, 10.0, 293.15, 20.0, 40.0, 4.0);
    let mut b = B::new("PI temperature control", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
    let cv = b.add(
        "th_convection",
        "Loss",
        150.0,
        0.0,
        &[("h", n(g)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))],
    );
    let q = b.add("th_heat_source", "Heater", -150.0, 0.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        "ctl_pid",
        "PI",
        -150.0,
        -120.0,
        &[
            ("meas", Value::Text("Mass | temperature".into())),
            ("sp", f(FnSpec::Const { v: ta + r })),
            ("target", Value::Text("Heater | P".into())),
            ("kp", n(kp)),
            ("ki", n(ki)),
            ("u_min", n(-5000.0)),
            ("u_max", n(5000.0)),
        ],
    );
    b.con(cv, "surface", m, "node");
    b.con(q, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 0.02;
    p.study.out_dt = 1.0;
    let res = run(&p, 0);
    let t = channel(&res, "Mass", "temperature");
    let sigma = (kp + g) / (2.0 * c);
    let wd = (ki / c - sigma * sigma).sqrt();
    let (a, bb) = (-r, (kp * r / c - sigma * r) / wd);
    let mut worst: f64 = 0.0;
    for (k, tm) in res.time.iter().enumerate() {
        let x = r + (-sigma * tm).exp() * (a * (wd * tm).cos() + bb * (wd * tm).sin());
        worst = worst.max((t[k] - ta - x).abs());
    }
    assert!(worst < 0.005 * r, "largest deviation from the second-order response {worst} K");
    // overshoot matches the exact analytical first peak of the underdamped loop (ζ ≈ 0.4)
    let mut ang = (-sigma * a + wd * bb).atan2(sigma * bb + wd * a);
    if ang <= 0.0 {
        ang += std::f64::consts::PI;
    }
    let t_pk = ang / wd;
    let peak_exact = r + (-sigma * t_pk).exp() * (a * (wd * t_pk).cos() + bb * (wd * t_pk).sin());
    let peak = t.iter().cloned().fold(0.0, f64::max) - ta;
    assert!(rel(peak, peak_exact) < 0.01, "overshoot peak {peak:.4} K vs exact {peak_exact:.4} K");
    // zero steady-state error, output inside the limits at the steady heat loss G·r
    assert!((last(&res, "Mass", "temperature") - ta - r).abs() < 1e-3);
    let u = last(&res, "PI", "output");
    assert!(rel(u, g * r) < 1e-3 && u > -5000.0 && u < 5000.0, "output {u}");
    assert!(last(&res, "PI", "error").abs() < 1e-3);
}
