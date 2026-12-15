#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Brake, trajectory and actuator links",
        "Chrono's ChLinkLock family: a spinning wheel on a bearing is stopped by a joint brake (ChLinkLockBrake) engaged at t = 0.5 s, a slider follows a spline track with a prescribed time law (ChLinkLockTrajectory), and a lock linear actuator (ChLinkLockLinActuator) oscillates a hanging mass.",
    );
    let wheel = b.add(
        "body",
        "Wheel",
        120.0,
        120.0,
        &[("density", n(7800.0)), ("pos", v3(0.0, 0.0, 0.0)), ("angvel", v3(0.0, 0.0, 20.0))],
    );
    b.set_geom(wheel, cyl_asset("Wheel", [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.2));
    let br = b.add(
        "joint_brake",
        "Brake",
        120.0,
        280.0,
        &[("tmax", n(30.0)), ("modulation", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 0.55, y1: 1.0 }))],
    );
    b.con(br, "A", wheel, "frame");
    // the brake only applies a torque: the wheel needs its own bearing (about its spin axis z)
    let bearing = b.add("revolute", "WheelBearing", 120.0, 440.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(bearing, "A", wheel, "frame");
    let slider = b.add("body", "Slider", 320.0, 120.0, &[("density", n(1000.0)), ("pos", v3(1.0, 0.0, 0.0))]);
    b.set_geom(slider, box_asset("Slider", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let tr = b.add(
        "trajectory",
        "Track",
        320.0,
        280.0,
        &[("pa", v3(1.0, 0.0, 0.0)), ("points", Value::Text("1 0 0; 1.4 0.4 0; 1.8 0 0; 2.2 -0.4 0; 2.6 0 0".into())), ("fn", f(FnSpec::Ramp { y0: 0.0, slope: 0.5 }))],
    );
    b.con(tr, "A (follower)", slider, "frame");
    let mass = b.add("body", "Mass", 520.0, 120.0, &[("density", n(2000.0)), ("pos", v3(3.5, 0.0, 0.5))]);
    b.set_geom(mass, sphere_asset("Mass", [0.0; 3], 0.08));
    let act = b.add(
        "lin_actuator",
        "Actuator",
        520.0,
        280.0,
        &[("pt_mode", ch("Absolute")), ("pa", v3(3.5, 0.0, 0.5)), ("pb", v3(3.5, 0.0, 1.2)), ("offset", n(-1.0)), ("fn", f(FnSpec::Sine { amp: 0.15, freq: 1.0, phase: 0.0, offset: 0.0 }))],
    );
    b.con(act, "A", mass, "frame");
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.solver_qr = true;
    b.p
}
