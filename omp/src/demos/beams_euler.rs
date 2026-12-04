#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Euler beam frame", "After demo_FEA_beamsEuler: an L-shaped frame of corotational Euler beams (FE Line Part along a polyline) clamped at its base, loaded at its tip by a force of 50 N along +y and 50 N along −z (70.7 N). Check (self weight off, damping raised to beta = 0.002 so that it settles): beam theory for the 50 N (+y) and -50 N (z) tip load (section 12 x 25 mm, E = 200 GPa, G J = 774 N m^2) gives y = 50 N * (0.5^3 + 0.6^3) m^3 / (3 EI_y) + 0.5 m * (50 N * 0.5 m) * 0.6 m / (G J) = 2.9 + 5.0 + 9.7 = 17.6 mm (run: 17.6 mm), z = -50 N * 0.5^3 / (3 EI_z) - 25 N m * 0.6 m * 0.5 m / EI_z = -3.07 mm (run: -3.2 mm) and x = +1.44 mm (run: 1.24 mm, 14 % less, not isolated). The example itself keeps the self weight (25 N) and the light damping, so it rings about these values.");
    let fr = b.add("fe_line", "Frame", 320.0, 200.0, &[("element", ch("Euler beam")), ("size", n(0.05)), ("min_size", n(0.05)), ("wy", n(0.012)), ("wz", n(0.025)), ("E", n(2e11))]);
    b.set_fe(fr, line(vec![[0.0; 3], [0.0, 0.0, 0.6], [0.5, 0.0, 0.6]], vec![]));
    b.fix(fr, "end A", 120.0, 200.0);
    let fz = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 50.0, -50.0)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.1, y1: 1.0 }))]);
    b.con(fz, "to", fr, "end B");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
