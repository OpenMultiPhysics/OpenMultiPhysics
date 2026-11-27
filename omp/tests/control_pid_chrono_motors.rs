//! PID Controller driving the set-points of Chrono motors (ctl_pid → torque source, rotary motor, linear
//! actuator). First-order plants with closed-form responses:
//! * speed control of an inertia J with viscous drag b through a torque source, T = K_p·e: ω → K_p·r/(b + K_p)
//!   with time constant J/(b + K_p), i.e. a steady-state error r/(1 + K_p/b); with integral action the error
//!   vanishes and T → b·r; at the output limit the torque clamps and the integral stops (anti-windup);
//! * position servo (rotary motor in speed mode, ω_cmd = K_p·(r − θ)): θ = r·(1 − e^(−K_p·t));
//! * cruise control of a mass with viscous drag through a linear actuator in force mode (same law as the shaft);
//! * the model check names the valid targets and refuses a motor in angle / position control.

mod common;
use common::*;

fn text(s: &str) -> Value {
    Value::Text(s.into())
}

/// Inertia `j` with viscous drag `b_drag` (torsion spring without stiffness to the ground) and a torque source,
/// driven by a PID measuring the shaft speed.
fn shaft_plant(j: f64, b_drag: f64, sp: f64, kp: f64, ki: f64, lim: f64) -> Project {
    let mut b = B::new("PID shaft speed", "");
    let sh = b.add("shaft", "Wheel", 300.0, 0.0, &[("inertia", n(j))]);
    let drag = b.add("torsion_spring", "Drag", 300.0, 150.0, &[("k", n(0.0)), ("c", n(b_drag))]);
    let tq = b.add("torque_source", "Drive", 100.0, 0.0, &[("torque", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        "ctl_pid",
        "Cruise",
        100.0,
        -150.0,
        &[("meas", text("Wheel | speed")), ("sp", f(FnSpec::Const { v: sp })), ("target", text("Drive | torque")), ("kp", n(kp)), ("ki", n(ki)), ("u_min", n(-lim)), ("u_max", n(lim))],
    );
    b.con(tq, "out", sh, "shaft");
    b.con(drag, "A", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

#[test]
fn p_only_speed_control_has_the_closed_form_steady_state_error() {
    let (j, bd, r, kp) = (2.0, 4.0, 10.0, 20.0);
    let res = run(&shaft_plant(j, bd, r, kp, 0.0, 1000.0), 0);
    let w = channel(&res, "Wheel", "speed");
    // closed loop J·ω' = K_p·(r − ω) − b·ω
    let (w_ss, tau) = (kp * r / (bd + kp), j / (bd + kp));
    let mut worst: f64 = 0.0;
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((w[k] - w_ss * (1.0 - (-t / tau).exp())).abs());
    }
    assert!(worst < 0.02 * w_ss, "largest deviation from the first-order response {worst} rad/s");
    // steady-state error r/(1 + K·G0), G0 = 1/b
    let e = last(&res, "Cruise", "error");
    assert!(rel(e, r / (1.0 + kp / bd)) < 1e-3, "error {e} rad/s");
    assert!(rel(last(&res, "Wheel", "speed"), w_ss) < 1e-3);
    assert!(rel(last(&res, "Drive", "motor torque").abs(), kp * e) < 1e-3, "torque {}", last(&res, "Drive", "motor torque"));
}

#[test]
fn integral_action_removes_the_error_and_the_output_clamps_without_windup() {
    let (j, bd, r) = (2.0, 4.0, 10.0);
    // PI: zero steady-state error, torque → b·r
    let res = run(&shaft_plant(j, bd, r, 20.0, 100.0, 1000.0), 0);
    assert!(rel(last(&res, "Wheel", "speed"), r) < 1e-3, "speed {}", last(&res, "Wheel", "speed"));
    assert!(rel(last(&res, "Cruise", "output"), bd * r) < 5e-3, "output {}", last(&res, "Cruise", "output"));
    // torque limit below b·r: the output sits at the limit, the speed settles at lim / b and the integral stays at zero
    let lim = 20.0;
    let res = run(&shaft_plant(j, bd, r, 20.0, 100.0, lim), 0);
    assert!(rel(last(&res, "Cruise", "output"), lim) < 1e-9, "output {}", last(&res, "Cruise", "output"));
    assert!(rel(last(&res, "Wheel", "speed"), lim / bd) < 5e-3, "speed {}", last(&res, "Wheel", "speed"));
    assert!(last(&res, "Cruise", "integral term").abs() < 1e-6, "integral {}", last(&res, "Cruise", "integral term"));
    assert!(channel(&res, "Cruise", "output").iter().all(|u| *u <= lim + 1e-9));
}

#[test]
fn servo_on_a_rotary_motor_in_speed_mode_follows_the_exponential() {
    let (r, kp) = (1.0, 5.0);
    let mut b = B::new("PID servo", "");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let arm = b.add("body", "Arm", 300.0, 80.0, &[("size", v3(0.4, 0.04, 0.04)), ("density", n(2700.0)), ("pos", v3(0.2, 0.0, 0.0))]);
    let m = b.add("motor_rot", "Servo", 300.0, 240.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.2, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    b.add("ctl_pid", "Position", 100.0, 80.0, &[("meas", text("Servo | angle")), ("sp", f(FnSpec::Const { v: r })), ("target", text("Servo | fn")), ("kp", n(kp)), ("u_min", n(-10.0)), ("u_max", n(10.0))]);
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

#[test]
fn cruise_control_with_a_linear_actuator_in_force_mode() {
    let (m, c, r, kp) = (2.0, 4.0, 1.0, 20.0);
    let mut b = B::new("PID cruise", "");
    let gnd = b.add("ground", "Ground", 80.0, 400.0, &[]);
    let sl = b.add("body", "Slider", 300.0, 80.0, &[("size", v3(0.1, 0.1, 0.1)), ("mass", n(m)), ("pos", v3(0.0, 1.0, 0.0))]);
    let act = b.add("motor_lin", "Actuator", 300.0, 240.0, &[("mode", ch("Force")), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    let dp = b.add("tsda", "Drag", 500.0, 160.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 1.0, 0.0)), ("pb", v3(-0.5, 1.0, 0.0)), ("k", n(0.0)), ("c", n(c)), ("l0", n(0.5))]);
    b.add("ctl_pid", "Cruise", 100.0, 80.0, &[("meas", text("Actuator | speed")), ("sp", f(FnSpec::Const { v: r })), ("target", text("Actuator | fn")), ("kp", n(kp)), ("u_min", n(-100.0)), ("u_max", n(100.0))]);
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
    assert!(worst < 0.02 * v_ss, "largest deviation from the first-order response {worst} m/s");
    assert!(rel(last(&res, "Actuator", "speed"), v_ss) < 2e-3);
    // the actuator force balances the drag, F = c·v
    assert!(rel(last(&res, "Actuator", "force").abs(), c * v_ss) < 5e-3, "force {}", last(&res, "Actuator", "force"));
}

#[test]
fn model_check_lists_the_targets_and_refuses_trajectory_set_points() {
    use omp::validate::validate;
    let errors = |p: &Project| -> Vec<String> { validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect() };
    // a motor in angle control: its set-point is a trajectory
    let mut b = B::new("PID angle motor", "");
    let gnd = b.add("ground", "Ground", 0.0, 0.0, &[]);
    let arm = b.add("body", "Arm", 200.0, 0.0, &[("size", v3(0.4, 0.04, 0.04)), ("pos", v3(0.2, 0.0, 0.0))]);
    let m = b.add("motor_rot", "Servo", 100.0, 100.0, &[("mode", ch("Angle")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.2, 0.0, 0.0))]);
    b.con(m, "rotor", arm, "frame");
    b.con(m, "stator", gnd, "frame");
    let pid = b.add("ctl_pid", "PID", 0.0, -100.0, &[("meas", text("Servo | angle")), ("target", text("Servo | fn"))]);
    let e = errors(&b.p).join(" / ");
    assert!(e.contains("trajectory") && e.contains("Torque"), "{e}");
    // an attribute that cannot be driven: the message lists the valid ones
    b.p.set(pid, "target", text("Arm | mass"));
    let e = errors(&b.p).join(" / ");
    for want in ["Rotary Motor | fn", "Linear Actuator | fn", "Speed Motor | speed", "Torque Source | torque", "Convection | h", "Expansion Valve | opening", "Heat Flow Source | P"] {
        assert!(e.contains(want), "'{want}' missing in: {e}");
    }
}
