//! Model check of the PID Controller targets: a controller whose target is the set-point `fn` of a Rotary Motor in
//! angle control (the set-point is a trajectory, not a force or a speed) is refused with a message naming the
//! trajectory and the Torque mode, and a target that cannot be driven (`Arm | mass`) is refused with a message listing
//! the valid targets (Rotary Motor | fn, Linear Actuator | fn, Speed Motor | speed, Torque Source | torque,
//! Convection (heat network) | h, Expansion Valve | opening, Heat Flow Source | P).

use crate::common::*;

#[test]
fn model_check_lists_the_targets_and_refuses_trajectory_set_points() {
    use omp::validate::validate;
    let errors =
        |p: &Project| -> Vec<String> { validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect() };
    // a motor in angle control: its set-point is a trajectory
    let mut b = B::new("PID angle motor", "");
    let gnd = b.add("ground", "Ground", 0.0, 0.0, &[]);
    let arm = b.add("body", "Arm", 200.0, 0.0, &[("pos", v3(0.2, 0.0, 0.0))]);
    b.set_geom(arm, box_asset("Arm", [0.0; 3], [0.4, 0.04, 0.04], [0.0; 3]));
    let m = b.add(
        "motor_rot",
        "Servo",
        100.0,
        100.0,
        &[("mode", ch("Angle")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.2, 0.0, 0.0))],
    );
    b.con(m, "rotor", arm, "frame");
    b.con(m, "stator", gnd, "frame");
    let pid = b.add(
        "ctl_pid",
        "PID",
        0.0,
        -100.0,
        &[("meas", pid_text("Servo | angle")), ("target", pid_text("Servo | fn"))],
    );
    let e = errors(&b.p).join(" / ");
    assert!(e.contains("trajectory") && e.contains("Torque"), "{e}");
    // an attribute that cannot be driven: the message lists the valid ones
    b.p.set(pid, "target", pid_text("Arm | mass"));
    let e = errors(&b.p).join(" / ");
    for want in [
        "Rotary Motor | fn",
        "Linear Actuator | fn",
        "Speed Motor | speed",
        "Torque Source | torque",
        "Convection (heat network) | h",
        "Expansion Valve | opening",
        "Heat Flow Source | P",
    ] {
        assert!(e.contains(want), "'{want}' missing in: {e}");
    }
}
