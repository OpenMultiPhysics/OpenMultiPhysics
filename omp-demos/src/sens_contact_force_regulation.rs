#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, FnSpec, LinearSolver, Project, StudyKind, Value};

const MASS: f64 = 2.0;
const HALF_H: f64 = 0.08;
const G: f64 = 9.81;
const FT: f64 = 40.0;
const KI: f64 = 5.0;

/// Contact-force regulation: the normal force read by a Contact Force Sensor sets the push of a Linear Actuator through an integrator.
///
/// A block of m = 2 kg rests on a floor and is pressed down by the actuator force F. The sensor reads the normal force
/// fn = m·g + F (19.62 N + F). A Signal Sum forms e = F_t - fn with the target F_t = 40 N and a State-Space block integrates
/// F' = K_i·e, K_i = 5 1/s, so F' = K_i·(F_t - m·g - F) and
///   F(t) = (F_t - m·g)·(1 - exp(-K_i·t)),  fn(t) = F_t - (F_t - m·g)·exp(-K_i·t),
/// with F -> F_t - m·g = 20.38 N and fn -> 40 N (time constant 0.2 s; fn passes 30 N at t = 0.14 s). The tangential force is zero.
pub fn build() -> Project {
    let mut b = B::new(
        "Contact force regulation - a force sensor and an integrator set a pushing force",
        "A 2 kg block rests on a floor and is pressed down by a Linear Actuator in force control. A Contact Force Sensor on the block reads the normal force fn = m·g + F (19.62 N + the push F); a Signal Sum forms the error 40 N - fn, a State-Space block integrates it with gain 5 1/s, and a Signal Actuator (0 to 200 N) writes the integral to the actuator force. The tangential force output ends in a monitor gain. Analytic check: F' = 5·(40 - m·g - F), so F(t) = 20.38·(1 - exp(-5t)) N and fn(t) = 40 - 20.38·exp(-5t) N: the regulated normal force reaches 40 N with time constant 0.2 s (30 N at t = 0.14 s), the final push is 20.38 N and the tangential force stays zero.",
    );
    let floor = b.add("floor", "Floor", 60.0, 300.0, &[("young", n(5.0e6)), ("friction", n(0.5)), ("restitution", n(0.0))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [1.0, 1.0, 0.10], [0.0; 3]));
    let block = b.add(
        "body",
        "Block",
        420.0,
        300.0,
        &[("mass", n(MASS)), ("pos", v3(0.0, 0.0, HALF_H)), ("collide", yes()), ("young", n(5.0e6)), ("friction", n(0.5)), ("restitution", n(0.0))],
    );
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.24, 0.24, 2.0 * HALF_H], [0.0; 3]));
    let push = b.add("motor_lin", "Push", 240.0, 460.0, &[("mode", ch("Force")), ("pos", v3(0.0, 0.0, HALF_H)), ("axis", v3(0.0, 0.0, -1.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    let ground = b.add("ground", "Frame", 60.0, 460.0, &[]);
    let contact = b.add("sensor_contact", "Contact", 420.0, 120.0, &[("counterpart", txt("Floor")), ("rate", n(0.0))]);
    let err = b.add("ctl_sum", "Error", 620.0, 60.0, &[("s1", n(-1.0)), ("s2", n(0.0)), ("s3", n(0.0)), ("bias", n(FT))]);
    let integ = b.add("ctl_state_space", "Integrator", 780.0, 60.0, &[("a_mat", txt("0")), ("b_mat", txt(&format!("{KI}"))), ("c_mat", txt("1")), ("d_mat", txt("0")), ("x0", txt("0"))]);
    let act = b.add("ctl_actuator", "PushCmd", 940.0, 60.0, &[("target", txt("Push | fn")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(0.0)), ("u_max", n(200.0))]);
    let tmon = b.add("ctl_gain", "FtMon", 620.0, 200.0, &[("gain", n(1.0)), ("bias", n(0.0))]);
    b.con(push, "slider", block, "frame");
    b.con(push, "guide", ground, "frame");
    b.con(contact, "body", block, "frame");
    b.con(contact, "fn", err, "in1");
    b.con(err, "out", integ, "in1");
    b.con(integ, "out1", act, "in");
    b.con(contact, "ft", tmon, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.max_iters = 200;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
