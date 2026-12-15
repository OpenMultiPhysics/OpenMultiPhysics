#![allow(unused_imports)]
use super::*;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Static tip load on an ANCF 3443 shell strip, compared with beam theory.
pub fn build() -> Project {
    let mut b = B::new(
        "ANCF 3443 shell strip - static tip load",
        "A 1 m x 0.2 m strip of ANCF 3443 shell elements (4 nodes, full 3D elasticity, t = 10 mm, E = 100 MPa, nu = 0, 10 x 2 elements, no self weight) is clamped at x = 0 and carries a 1 N total load on its free edge (shared equally by the edge nodes), solved as a static nonlinear problem. Check, Euler-Bernoulli beam theory for the strip with I = b t^3 / 12 = 1.667e-8 m4: tip deflection P L^3 / (3 E I) = 200 mm. Run: 190 mm (5 % below: the 3443 element has no assumed-strain treatment and locks in thickness; the 3423 element of the other ANCF example does not).",
    );
    let sh = b.add("fe_shell", "Strip", 320.0, 200.0, &[("element", ch("ANCF shell 3443 (4-node)")), ("t", n(0.01)), ("E", n(1e8)), ("nu", n(0.0)), ("rho", n(500.0)), ("damping", n(0.0)), ("gravity", Value::Bool(false))]);
    b.set_geom(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.1]), size: pv2([1.0, 0.2]), angle_deg: pnum(0.0) })],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])],
            0.1,
        ),
    );
    b.fix(sh, "root", 120.0, 200.0);
    let load = b.add("force", "Tip", 520.0, 200.0, &[("dir", v3(0.0, 0.0, -1.0))]);
    b.con(load, "to", sh, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
