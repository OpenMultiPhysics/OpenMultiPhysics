#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Prismatic limits", "After demo_MBS_prismatic_limits: a block slides down an inclined prismatic guide whose travel is limited to [−0.5, 0.5] m (ChLinkLockPrismatic with LimitZ). Checks: on the 45 deg guide the block accelerates at g sin 45 deg = 6.94 m/s^2 (x velocity 0.981 m/s at 0.2 s, as g/2 * t) and hits the stop at 0.5 m of travel after sqrt(2 * 0.5 / 6.94) = 0.380 s, where it stays: x = 0.5 cos 45 deg = 0.3536 m, z = 0.6464 m (run: 0.3536 / 0.6464 m, at rest from 0.4 s).");
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let blk = b.add("body", "Block", 380.0, 120.0, &[("mass", n(5.0)), ("pos", v3(0.0, 0.0, 1.0))]);
    b.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let j = b.add("prismatic", "Rail", 230.0, 200.0, &[("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(std::f64::consts::FRAC_1_SQRT_2, 0.0, -std::f64::consts::FRAC_1_SQRT_2)), ("limits", Value::Bool(true)), ("lim_min", n(-0.5)), ("lim_max", n(0.5))]);
    b.con(j, "A", blk, "frame");
    b.con(j, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
