#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("HMMWV", "After demo_VEH_HMMWV: the full HMMWV model (double-wishbone suspensions, Pitman-arm steering, shafts power-train, TMeasy tires) accelerates on flat rigid terrain with an open-loop throttle ramp (0.7 from 2 s), then brakes with the pedal at 0.5 from 6.5 s. There is no ABS and the 4000 N·m brakes lock the wheels above a pedal level of about 0.55 (longitudinal slip −1, a much longer stop), so the pedal is kept below that: mean deceleration about 6 m/s² (0.65 g, wheel slip above −0.21 while rolling), stop 2.0 s and 11.75 m after the pedal is first pressed at 6.0 s.");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Flat rigid"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[
        ("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.7], [6.0, 0.7], [6.1, 0.0]] })),
        ("braking", f(FnSpec::Table { pts: vec![[0.0, 0.0], [6.0, 0.0], [6.5, 0.5], [10.0, 0.5]] })),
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
