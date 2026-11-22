#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Prismatic limits", "After demo_MBS_prismatic_limits: a block slides down an inclined prismatic guide whose travel is limited to [−0.5, 0.5] m (ChLinkLockPrismatic with LimitZ).");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let blk = b.add("body", "Block", 380.0, 120.0, &[("size", v3(0.2, 0.2, 0.2)), ("mass", n(5.0)), ("pos", v3(0.0, 0.0, 1.0))]);
    let j = b.add("prismatic", "Rail", 230.0, 200.0, &[("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(std::f64::consts::FRAC_1_SQRT_2, 0.0, -std::f64::consts::FRAC_1_SQRT_2)), ("limits", Value::Bool(true)), ("lim_min", n(-0.5)), ("lim_max", n(0.5))]);
    b.con(j, "A", blk, "frame");
    b.con(j, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
