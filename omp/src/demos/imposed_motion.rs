#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Imposed motion", "After demo_MBS_imposed_motion: a body follows an imposed trajectory (ChLinkMotionImposed): X from a table (as imported from a CSV file), Z a sine, plus a rotation about Z.");
    let blk = b.add("body", "Follower", 400.0, 120.0, &[("size", v3(0.2, 0.1, 0.05)), ("mass", n(1.0))]);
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
