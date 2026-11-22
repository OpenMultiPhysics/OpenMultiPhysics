#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("HMMWV", "After demo_VEH_HMMWV: the full HMMWV model (double-wishbone suspensions, Pitman-arm steering, shafts power-train, TMeasy tires) accelerates on flat rigid terrain with an open-loop throttle ramp, then brakes.");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Flat rigid"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[
        ("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.7], [6.0, 0.7], [6.1, 0.0]] })),
        ("braking", f(FnSpec::Table { pts: vec![[0.0, 0.0], [6.0, 0.0], [6.5, 0.6], [10.0, 0.6]] })),
    ]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
