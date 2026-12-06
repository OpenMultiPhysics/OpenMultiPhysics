//! PID Controller (P only) as a position servo on a Rotary Motor in speed mode (ctl_pid → motor `fn`): the motor
//! imposes the commanded speed ω_cmd = K_p·(r − θ), so θ' = K_p·(r − θ) and θ(t) = r·(1 − e^(−K_p·t)) with
//! r = 1 rad and K_p = 5 /s (τ = 0.2 s), run for 2 s at dt = 1 ms. Tolerances: the largest deviation from the exponential
//! is below 1 % of r (controller sampling), the final angle is within 1e-3 rad of r (10 τ), and at 0.5 s the speed
//! command and the motor speed agree to 2 % of K_p·r (the motor imposes the command).

use crate::common::*;

#[test]
fn servo_on_a_rotary_motor_in_speed_mode_follows_the_exponential() {
    let (r, kp) = (1.0, 5.0);
    let mut b = B::new("PID servo", "");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let arm = b.add("body", "Arm", 300.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.2, 0.0, 0.0))]);
    b.set_geom(arm, box_asset("Arm", [0.0; 3], [0.4, 0.04, 0.04], [0.0; 3]));
    let m = b.add("motor_rot", "Servo", 300.0, 240.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.2, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    b.add("ctl_pid", "Position", 100.0, 80.0, &[("meas", pid_text("Servo | angle")), ("sp", f(FnSpec::Const { v: r })), ("target", pid_text("Servo | fn")), ("kp", n(kp)), ("u_min", n(-10.0)), ("u_max", n(10.0))]);
    b.con(m, "rotor", arm, "frame");
    b.con(m, "stator", gnd, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let res = run(&p, 0);
    let th = channel(&res, "Servo", "angle");
    let mut worst: f64 = 0.0;
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((th[k] - r * (1.0 - (-kp * t).exp())).abs());
    }
    assert!(worst < 0.01 * r, "largest deviation from the exponential {worst} rad");
    assert!((last(&res, "Servo", "angle") - r).abs() < 1e-3);
    // the speed command and the motor speed agree (the motor imposes it)
    let cmd = channel(&res, "Position", "output");
    let w = channel(&res, "Servo", "speed");
    let k = res.time.iter().position(|t| *t >= 0.5).unwrap();
    assert!((cmd[k] - w[k]).abs() < 0.02 * kp * r, "command {} vs speed {}", cmd[k], w[k]);
}
