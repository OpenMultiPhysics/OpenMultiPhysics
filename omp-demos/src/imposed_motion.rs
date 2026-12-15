#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Imposed motion", "After demo_MBS_imposed_motion: a body follows an imposed trajectory (ChLinkMotionImposed): X from a table (as imported from a CSV file), Z a sine, plus a rotation about Z. Check: the body follows the table (x = 0.125 m at 0.25 s, 0.5 m from 1 s to 2 s, 0 at 3 s), z = 0.1 sin(2 pi t) m (0.1 m at 0.25 s) and a yaw ramp of 1 rad/s (3 rad = 171.89 deg at 3 s); the run reproduces all of these to six digits.");
    let blk = b.add("body", "Follower", 400.0, 120.0, &[("mass", n(1.0))]);
    b.set_geom(blk, box_asset("Follower", [0.0; 3], [0.2, 0.1, 0.05], [0.0; 3]));
    let pm = b.add("prescribed_motion", "Trajectory", 200.0, 200.0, &[
        ("x", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.5], [2.0, 0.5], [3.0, 0.0]] })),
        ("z", f(FnSpec::Sine { amp: 0.1, freq: 1.0, phase: 0.0, offset: 0.0 })),
        ("angle", f(FnSpec::Ramp { y0: 0.0, slope: 1.0 })),
    ]);
    b.con(pm, "to", blk, "frame");
    b.note(80.0, 40.0, "Each history can be imported from a CSV file (Data file option in the function editor).");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
