#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let (l, h, p) = (1.0f64, 0.05f64, 1e3f64);
    let (a, d) = (0.1f64, 0.08f64);
    let mut b = B::new(
        "RBE3 coupling with an offset reference point: moment transfer",
        "A steel cantilever (1 x 0.05 x 0.05 m, Hexa 8 corotational, E = 210 GPa, nu = 0.3) clamped at x = 0 and loaded by a force of 1 kN in -z on a reference body that sits off the tip face: a = 0.1 m ahead of the face (along x) and d = 0.08 m to the side (along y) of its centroid. \
         The distributing coupling (RBE3) hands the face the force through its centroid plus the couple of the offset, so the face is loaded statically equivalent to the force at the reference point: the force F = 1 kN and the couple M = r x F with r = (a, d, 0) and F = (0, 0, -F), i.e. M = (-F d, F a, 0) = (-80, 100, 0) N m about the face centroid. \
         Checks: the support carries F = 1 kN; the coupling reports a torque of F d = 80 N m about x (torsion) and F a = 100 N m about y (bending), and no torque about z; the reference point sags by F (L^3/3 + a L^2 + a^2 L) / (E I) = 4.05 mm for the bending part (Euler beam, I = h^4/12), the Hexa 8 mesh about 4 % stiffer. Mirroring the offset (a, d -> -a, -d) reverses the torques; a reference at the centroid carries no torque (see the test rbe3_offset_reference_moment).",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        340.0,
        200.0,
        &[("element", ch("Hexa 8 (corotational)")), ("E", n(2.1e11)), ("nu", n(0.3)), ("rho", n(7800.0)), ("gravity", Value::Bool(false))],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [l, h, h], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.0125),
        ElemShape::Hex8,
        0.0125,
        0.0125,
        1.3,
    );
    b.fix(bar, "root", 120.0, 200.0);
    let pos = [l + a, h / 2.0 + d, h / 2.0];
    let refb = b.add("body", "Reference", 740.0, 200.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.01)), ("pos", v3(pos[0], pos[1], pos[2]))]);
    let rbe = b.add("fe_rbe3", "RBE3", 540.0, 200.0, &[]);
    b.con(rbe, "nodes", bar, "tip");
    b.con(rbe, "ref", refb, "frame");
    let f = b.add("force", "TipLoad", 740.0, 340.0, &[("dir", v3(0.0, 0.0, -p)), ("point", v3(pos[0], pos[1], pos[2]))]);
    b.con(f, "to", refb, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
