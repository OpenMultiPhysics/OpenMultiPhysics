#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Sedan lane change", "After demo_VEH_paths: a sedan follows an ISO double-lane-change path at 15 m/s with Chrono's path-follower driver (lateral PID + speed PID).");
    let v = b.add("vehicle_wheeled", "Sedan", 360.0, 200.0, &[("model", ch("Sedan")), ("init_pos", v3(0.0, 0.0, 0.5)), ("init_speed", n(15.0))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(50.0))]);
    let d = b.add("vehicle_driver", "PathFollower", 520.0, 380.0, &[("type", ch("Path follower")), ("path", ch("Double lane change")), ("path_length", n(50.0)), ("offset", n(4.0)), ("speed", f(FnSpec::Const { v: 15.0 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
