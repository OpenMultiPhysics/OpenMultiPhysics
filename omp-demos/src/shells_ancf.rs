#![allow(unused_imports)]
use super::*;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF 3423 shell", "After demo_FEA_shellsANCF_3423_3443: a 1 × 0.2 m ANCF shell strip clamped at x = 0 falls under gravity.");
    let sh = b.add("fe_shell", "Strip", 320.0, 200.0, &[("element", ch("ANCF shell 3423 (4-node)")), ("t", n(0.01)), ("E", n(2e8)), ("nu", n(0.3)), ("rho", n(500.0)), ("damping", n(0.05))]);
    b.set_geom(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.1]), size: pv2([1.0, 0.2]), angle_deg: pnum(0.0) })],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0])],
            0.1,
        ),
    );
    b.fix(sh, "root", 120.0, 200.0);
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
