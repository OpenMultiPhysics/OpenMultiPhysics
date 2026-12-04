#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF beams", "After demo_FEA_beamsANCF: two 1 m cantilevers under self weight, one of ANCF 3333 (three-node, quadratic) and one of ANCF 3243 elements. Check: with EI = 1.33 N m^2 and the weight w = rho A g = 31.4 N/m the load is w L^3 / EI = 23.6, far into the large-deflection range (linear theory would give 2.94 m for a 1 m beam): the static heavy-cantilever elastica gives a tip drop of 0.850 m and a tip shortening of 0.599 m. After 1 s the 3243 beam is at (-0.600, -0.862) m (z, x as displacements, still settling), the 3333 beam at (-0.719, -0.908) m; both swing between about -0.56 and -0.91 m.");
    let a = b.add("fe_line", "ANCF3333", 320.0, 120.0, &[("element", ch("ANCF beam 3333")), ("size", n(0.1)), ("min_size", n(0.1)), ("wy", n(0.02)), ("wz", n(0.02)), ("E", n(1e8)), ("nu", n(0.0)), ("rho", n(8000.0)), ("damping", n(0.01))]);
    b.set_fe(a, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    let c = b.add("fe_line", "ANCF3243", 320.0, 300.0, &[("element", ch("ANCF beam 3243")), ("size", n(0.1)), ("min_size", n(0.1)), ("wy", n(0.02)), ("wz", n(0.02)), ("E", n(1e8)), ("nu", n(0.0)), ("rho", n(8000.0)), ("damping", n(0.01))]);
    b.set_fe(c, line(vec![[0.0, 0.5, 0.0], [1.0, 0.5, 0.0]], vec![]));
    b.fix(a, "end A", 120.0, 120.0);
    b.fix(c, "end A", 120.0, 300.0);
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
