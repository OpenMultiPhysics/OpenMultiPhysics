//! Cruise control of a mass with viscous drag through a Linear Actuator in force mode (ctl_pid → actuator `fn`, same law
//! as the shaft speed control): m = 2 kg, drag c = 4 N·s/m (a damper to ground), speed reference r = 1 m/s, K_p = 20.
//! Closed loop m·v' = K_p·(r − v) − c·v: v(t) = v_ss·(1 − e^(−t/τ)) with v_ss = K_p·r/(c + K_p) = 0.8333 m/s and
//! τ = m/(c + K_p) = 0.0833 s; the actuator force balances the drag, F = c·v_ss = 3.333 N. Tolerances: 1 % of v_ss on
//! the largest deviation from the first-order response (controller sampling at dt = 1 ms), 0.2 % on the final
//! speed, 0.5 % on the signed force.

use crate::common::*;

#[test]
fn cruise_control_with_a_linear_actuator_in_force_mode() {
    let (m, c, r, kp) = (2.0, 4.0, 1.0, 20.0);
    let mut b = B::new("PID cruise", "");
    let gnd = b.add("ground", "Ground", 80.0, 400.0, &[]);
    let sl = b.add("body", "Slider", 300.0, 80.0, &[("mass", n(m)), ("pos", v3(0.0, 1.0, 0.0))]);
    b.set_geom(sl, box_asset("Slider", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let act = b.add(
        "motor_lin",
        "Actuator",
        300.0,
        240.0,
        &[("mode", ch("Force")), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))],
    );
    let dp = b.add(
        "tsda",
        "Drag",
        500.0,
        160.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.0, 1.0, 0.0)),
            ("pb", v3(-0.5, 1.0, 0.0)),
            ("k", n(0.0)),
            ("c", n(c)),
            ("l0", n(0.5)),
        ],
    );
    b.add(
        "ctl_pid",
        "Cruise",
        100.0,
        80.0,
        &[
            ("meas", pid_text("Actuator | speed")),
            ("sp", f(FnSpec::Const { v: r })),
            ("target", pid_text("Actuator | fn")),
            ("kp", n(kp)),
            ("u_min", n(-100.0)),
            ("u_max", n(100.0)),
        ],
    );
    b.con(act, "slider", sl, "frame");
    b.con(act, "guide", gnd, "frame");
    b.con(dp, "A", sl, "frame");
    b.con(dp, "B", gnd, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.005;
    let res = run(&p, 0);
    let v = channel(&res, "Actuator", "speed");
    let (v_ss, tau) = (kp * r / (c + kp), m / (c + kp));
    let mut worst: f64 = 0.0;
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((v[k] - v_ss * (1.0 - (-t / tau).exp())).abs());
    }
    assert!(worst < 0.01 * v_ss, "largest deviation from the first-order response {worst} m/s");
    assert!(rel(last(&res, "Actuator", "speed"), v_ss) < 2e-3);
    // the signed actuator force along +x balances the drag, F = +c·v_ss
    let f_act = last(&res, "Actuator", "force");
    assert!(f_act > 0.0 && rel(f_act, c * v_ss) < 5e-3, "signed force {f_act} N vs +{} N", c * v_ss);
}
