#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("BST drape", "After demo_FEA_shellsBST: a thin square sheet of Kirchhoff BST triangles held at two corners swings down and drapes under gravity (large rotations of rotation-free triangles, whose curvature comes from the neighbouring triangles; the free edge swings through about 1.2 m within the first second).");
    let sh = b.add("fe_shell", "Sheet", 320.0, 200.0, &[("element", ch("BST thin shell (triangle)")), ("size", n(0.05)), ("min_size", n(0.05)), ("t", n(0.002)), ("E", n(1e7)), ("nu", n(0.3)), ("rho", n(1000.0)), ("beta", n(1e-3))]);
    b.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.0, 0.0], size: [0.6, 0.6], angle: 0.0 })], vec![near_area("corner A", [-0.3, -0.3, 0.0]), near_area("corner B", [-0.3, 0.3, 0.0])]));
    b.fix(sh, "corner A", 120.0, 120.0);
    b.fix(sh, "corner B", 120.0, 280.0);
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
