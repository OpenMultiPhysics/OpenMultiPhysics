#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("ANCF 3833 shell", "After demo_FEA_shellsANCF_3833: a cantilever plate of 8-node (quadratic) ANCF shell elements under a tip load. Check: the 100 N fixed-direction load on the 1 m x 0.2 m plate (t = 10 mm, E = 2 GPa, nu = 0.3) is a large-deflection problem (P L^2 / EI = 3 for the beam stiffness EI = 33.3 N m^2): the static elastica gives a tip deflection of -0.603 m with a tip shortening of 0.254 m, or -0.579 m / 0.231 m with the plate stiffness E b t^3 / (12 (1 - nu^2)) = 36.6 N m^2; the 0.2 m strip lies between the two because the anticlastic bending is only partly restrained. The damped run swings between -0.54 and -0.70 m and ends at -0.587 m / -0.241 m after 1 s (the 20 x 4 mesh is within 0.5 % of the converged -0.59 m; the former 10 x 2 mesh was 4 % too stiff). Run time about 60 s.");
    let sh = b.add("fe_shell", "Plate", 320.0, 200.0, &[("element", ch("ANCF shell 3833 (8-node)")), ("t", n(0.01)), ("E", n(2e9)), ("nu", n(0.3)), ("rho", n(1000.0)), ("damping", n(0.05)), ("gravity", Value::Bool(false))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.1]), size: pv2([1.0, 0.2]), angle_deg: pnum(0.0) })],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])],
            0.05,
        ),
        ElemShape::Quad8,
        0.05,
        0.05,
        1.3,
    );
    b.fix(sh, "root", 120.0, 200.0);
    let fz = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -100.0)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 1.0 }))]);
    b.con(fz, "to", sh, "tip");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
