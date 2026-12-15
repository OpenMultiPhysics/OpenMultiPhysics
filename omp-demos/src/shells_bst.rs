#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("BST drape", "After demo_FEA_shellsBST: a thin square sheet of Kirchhoff BST triangles held at two corners swings down and drapes under gravity (large rotations of rotation-free triangles, whose curvature comes from the neighbouring triangles; the free edge swings through about 1.2 m within the first second). Check: held along one edge (the two corners of the same side) the sheet behaves first like a rigid plate on a hinge: released horizontally it swings to the opposite horizontal, so its free edge travels 2 * 0.6 m = 1.2 m (run: peak displacement 1.19 m, the flexibility and damping take the rest); the rigid-plate quarter period is 1.18 * (pi / 2) * sqrt(2 L / (3 g)) = 0.37 s with L = 0.6 m.");
    let sh = b.add("fe_shell", "Sheet", 320.0, 200.0, &[("element", ch("BST thin shell (triangle)")), ("t", n(0.002)), ("E", n(1e7)), ("nu", n(0.3)), ("rho", n(1000.0)), ("beta", n(1e-3))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.0, 0.0]), size: pv2([0.6, 0.6]), angle_deg: pnum(0.0) })],
            vec![near_iface("corner A", [-0.3, -0.3, 0.0]), near_iface("corner B", [-0.3, 0.3, 0.0])],
            0.05,
        ),
        ElemShape::Tri3,
        0.05,
        0.05,
        1.3,
    );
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
