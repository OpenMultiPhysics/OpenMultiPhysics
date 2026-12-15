#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let (l, h, p) = (1.0f64, 0.05f64, 1e3f64);
    let mut b = B::new(
        "Cantilever loaded through an RBE3 coupling",
        "A steel cantilever (1 × 0.05 × 0.05 m, Hexa 8 corotational, E = 210 GPa, ν = 0.3) clamped at x = 0. A force of 1 kN in -z acts on a reference body at the centroid of the tip face; \
         the distributing coupling (RBE3, equal weights) hands F/n to every node of the tip face without stiffening it, as a single force on the face would. \
         Check: Timoshenko beam, δ = P L³/(3 E I) + P L/(κ G A) with I = h⁴/12 and κ = 5/6: 3.048 mm bending + 0.006 mm shear; the Hexa 8 mesh is within 6 % of it, and equal to the same load applied directly as nodal forces to better than 1e-6 (see the test rbe3_cantilever_matches_nodal_load). A rigid (RBE2) coupling would stiffen the section and deflect less.",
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
    let refb = b.add("body", "Reference", 740.0, 200.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.01)), ("pos", v3(l, h / 2.0, h / 2.0))]);
    let rbe = b.add("fe_rbe3", "RBE3", 540.0, 200.0, &[]);
    b.con(rbe, "nodes", bar, "tip");
    b.con(rbe, "ref", refb, "frame");
    let f = b.add("force", "TipLoad", 740.0, 340.0, &[("dir", v3(0.0, 0.0, -p)), ("point", v3(l, h / 2.0, h / 2.0))]);
    b.con(f, "to", refb, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
