#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Plate with a hole", "After demo_FEA_shellsReissner: a 0.4 × 0.2 m aluminium plate with a circular hole (rectangle minus circle, meshed with triangles split into quads, graded near the boundary) clamped at x = 0 and loaded at x = 0.4.");
    let pl = b.add("fe_shell", "Plate", 320.0, 200.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(0.003)), ("beta", n(1e-4))]);
    b.set_geom_mesh(
        pl,
        shell_asset(
            vec![
                geom_union(GeomOp::Rect { center: pv2([0.2, 0.1]), size: pv2([0.4, 0.2]), angle_deg: pnum(0.0) }),
                geom_sub(GeomOp::Circle { center: pv2([0.2, 0.1]), radius: pnum(0.05) }),
            ],
            vec![plane_iface("left", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("right", [0.4, 0.0, 0.0], [1.0, 0.0, 0.0])],
            0.04,
        ),
        ElemShape::Quad4,
        0.04,
        0.02,
        1.4,
    );
    b.fix(pl, "left", 120.0, 200.0);
    let fz = b.add("force", "EdgeLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -50.0)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 1.0 }))]);
    b.con(fz, "to", pl, "right");
    let s = &mut b.p.study;
    s.t_end = 0.2;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
