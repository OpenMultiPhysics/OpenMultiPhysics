#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "J2 elastoplastic bar (multiphysics)",
        "A steel bar (0.2 × 0.02 × 0.02 m, Hexa 8, ChMaterial3DStressPlasticJ2: E = 200 GPa, ν = 0.3, σ_y = 250 MPa, linear isotropic hardening H = 20 GPa) clamped at its root is pulled by a tensile traction that ramps to 300 MPa (1.2 σ_y) at 0.5 s and back to zero at 1 s. Check (uniaxial J2 with linear hardening; the law acts on the 2nd Piola-Kirchhoff stress S and the Green-Lagrange strain, and the pull is a nominal traction P on the reference area, so S = P/λ with λ = 1 + u/L): in the free part of the bar (λ² − 1)/2 = S/E + (S − σ_y)/H. At the peak P = 300 MPa (1.2 σ_y) this gives S = 298.8 MPa, a plastic strain (S − σ_y)/H = 2.44e-3 (equivalent plastic strain max, reproduced to 0.1 %), λ − 1 = 3.93e-3 and a tip displacement of 0.785 mm (the small-strain bilinear value is 0.80 mm with E_t = E·H/(E + H) = 18.18 GPa and ε_p = 2.5e-3, 1.9 % higher). After unloading the plastic strain remains: a permanent tip displacement of 0.49 mm. The clamped root restrains the lateral contraction of the incompressible plastic flow over about one bar width and lowers the tip displacement at the 1 cm mesh by 4 % at the peak (0.754 mm) and 6 % after unloading (0.458 mm); the mean plastic strain of the bar is 2.30e-3, 6 % below the free-part value.",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        360.0,
        200.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(200e9)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("sy", n(250e6)),
            ("h_iso", n(20e9)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [0.2, 0.02, 0.02], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [0.2, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.01),
        ElemShape::Hex8,
        0.01,
        0.01,
        1.3,
    );
    b.fix(bar, "root", 140.0, 200.0);
    let p = b.add(
        "pressure",
        "Pull",
        580.0,
        200.0,
        &[("p", n(3e8)), ("flip", Value::Bool(true)), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]] }))],
    );
    b.con(p, "surface", bar, "tip");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 5e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    b.p
}
