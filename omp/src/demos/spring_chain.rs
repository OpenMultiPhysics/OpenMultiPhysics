#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Spring chain", "A chain of 10 ChElementSpring elements (FE Line Part) hanging from a support with a mass at its end. Checks: ten springs of 5000 N/m in series give 500 N/m, so the 5 kg mass sags m g / k = 0.0981 m statically; released at the unstretched length it swings to twice that, 0.196 m (run: 0.194 m, the small damping removes the rest), with period 2 pi sqrt(m / k) = 0.628 s (run: 0.628 s).");
    let c = b.add("fe_line", "Chain", 320.0, 200.0, &[("element", ch("Spring-damper")), ("k", n(5e3)), ("c", n(2.0)), ("size", n(0.1)), ("min_size", n(0.1))]);
    b.set_fe(c, line(vec![[0.0; 3], [0.0, 0.0, -1.0]], vec![]));
    b.fix(c, "end A", 120.0, 200.0);
    let m = b.add("body", "Mass", 520.0, 200.0, &[("shape", ch("Sphere")), ("radius", n(0.05)), ("mass", n(5.0)), ("pos", v3(0.0, 0.0, -1.0))]);
    b.con(c, "end B", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
