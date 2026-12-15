#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomOp, convert::rect_edge_interfaces};
use omp_core::library::Domain;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Clamped plate modes",
        "Aluminium plate 0.6 × 0.4 × 4 mm clamped along edge x0 by a Fixed Support (Reissner 4-node shells). Kirchhoff theory: f1 ≈ 0.56/L²·√(D/ρh) ≈ 9.7 Hz (D = Eh³/(12(1−ν²))).",
    );
    let pl = b.add("fe_shell", "Plate", 300.0, 200.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(0.004))]);
    b.set_geom(
        pl,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.3, 0.2]), size: pv2([0.6, 0.4]), angle_deg: pnum(0.0) })],
            rect_edge_interfaces([0.3, 0.2], [0.6, 0.4], 0.0, ["edge x0", "edge x1", "edge y0", "edge y1"], Some(Domain::Mech)),
            0.05,
        ),
    );
    b.fix(pl, "edge x0", 120.0, 200.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
