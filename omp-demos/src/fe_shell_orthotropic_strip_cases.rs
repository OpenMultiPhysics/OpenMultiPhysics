#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::GeomOp;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

pub const LENGTH: f64 = 0.5;
pub const WIDTH: f64 = 0.05;
pub const THICKNESS: f64 = 0.005;
pub const EX: f64 = 100e9;
pub const EY: f64 = 10e9;
pub const GXZ: f64 = 5e9;
/// Load on every node of the tip edge [N]; the strip is meshed with 5 elements across the width, so 6 nodes carry it.
pub const NODE_LOAD: f64 = 2.0;
#[allow(dead_code)]
pub const TIP_NODES: f64 = 6.0;

/// Euler-Bernoulli tip deflection of the cantilever strip with the modulus `e` along its length, plus the shear deflection with shear modulus `g`
/// and shear correction 5/6: delta = P L^3 / (3 E I) + P L / (kappa G t b).
#[allow(dead_code)]
pub fn tip_deflection(e: f64) -> f64 {
    let p = NODE_LOAD * TIP_NODES;
    let i = WIDTH * THICKNESS.powi(3) / 12.0;
    p * LENGTH.powi(3) / (3.0 * e * i) + p * LENGTH / (5.0 / 6.0 * GXZ * THICKNESS * WIDTH)
}

/// Orthotropic cantilever strip, fibre along the length (0 deg) and across it (90 deg) as cases, loaded with a force per node on the tip edge.
pub fn build() -> Project {
    let mut b = B::new(
        "Orthotropic shell strip - fibre along and across the span (cases)",
        "A 0.5 m x 0.05 m x 5 mm cantilever strip of an orthotropic shell material (Reissner shell, Ex = 100 GPa, Ey = 10 GPa, Gxy = 5 GPa, Gxz = 5 GPa, nu_xy = 0.3, typical of a unidirectional carbon/epoxy ply; Jones, Mechanics of Composite Materials) is clamped at x = 0. The fibre angle in the plane is the case parameter [fiber]: 0 deg puts the stiff direction along the span, 90 deg across it. The tip edge (6 nodes of the 50 x 5 element mesh) carries a force of 2 N on every node (force option 'Per node'), 12 N in total, no gravity. Check (beam theory of the strip with free lateral edges, whose bending stiffness is Ex I exactly, plus the shear deflection with the correction 5/6): delta = P L^3 / (3 E_span I) + P L / (5/6 G_xz t b) with I = b t^3 / 12, i.e. 9.606 mm for the fibre along the span (E_span = Ex) and 96.01 mm across it (E_span = Ey): the ratio is Ex / Ey = 10. Run (tip mean displacement z, 50 x 5 Quad4 mesh): 9.589 mm (-0.18 %) and 95.95 mm (-0.06 %).",
    );
    let sh = b.add(
        "fe_shell",
        "Strip",
        340.0,
        200.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(THICKNESS)),
            ("material", ch("Orthotropic")),
            ("Ex", n(EX)),
            ("Ey", n(EY)),
            ("nuxy", n(0.3)),
            ("Gxy", n(5e9)),
            ("Gxz", n(GXZ)),
            ("Gyz", n(3.5e9)),
            ("fiber", Value::Param("fiber".into())),
            ("rho", n(1600.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        sh,
        shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.5 * LENGTH, 0.5 * WIDTH]), size: pv2([LENGTH, WIDTH]), angle_deg: pnum(0.0) })], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [LENGTH, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.01),
        ElemShape::Quad4,
        0.01,
        0.01,
        1.0,
    );
    b.fix(sh, "root", 120.0, 200.0);
    let f = b.add("force", "TipLoad", 560.0, 200.0, &[("dir", v3(0.0, 0.0, -NODE_LOAD)), ("distribute", ch("Per node"))]);
    b.con(f, "to", sh, "tip");
    b.p.cases.cases = vec![Case { name: "Fibre along span".into(), active: true }, Case { name: "Fibre across span".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "fiber".into(), unit: "deg".into(), description: "fibre angle from the span axis".into(), values: vec![0.0, 90.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
