#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Truck with payload", "A MAN 5t truck carries a 1 t payload on a spring-damper mount wired to the vehicle chassis (the chassis is an ordinary rigid body of the model). A braking manoeuvre excites the payload.");
    let v = b.add("vehicle_wheeled", "Truck", 360.0, 200.0, &[("model", ch("MAN 5t truck")), ("init_pos", v3(0.0, 0.0, 0.7)), ("init_speed", n(10.0))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Rigid box patch"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.5, y1: 0.8 }))]);
    let load = b.add("body", "Payload", 600.0, 80.0, &[("size", v3(1.2, 1.2, 1.0)), ("mass", n(1000.0)), ("pos", v3(-2.0, 0.0, 2.3))]);
    let mount = b.add("bushing", "Mount", 480.0, 80.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, -0.5)), ("type", ch("Spherical (translations only)")), ("kt", v3(2e5, 2e5, 5e5)), ("ct", v3(5e3, 5e3, 5e3))]);
    let guide = b.add("align", "AntiRotation", 480.0, 0.0, &[]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    b.con(mount, "A", load, "frame");
    b.con(mount, "B", v, "chassis");
    b.con(guide, "A", load, "frame");
    b.con(guide, "B", v, "chassis");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
