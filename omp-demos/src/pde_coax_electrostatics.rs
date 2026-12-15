#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Project, StudyKind, Value};

/// Electrostatic potential of a coaxial cable cross-section (inner conductor at 1 V, shield at
/// 0 V, polyethylene ε_r = 2.25) with the coefficient-form PDE component (`pde_field_2d`,
/// Electrostatics, Lagrange P2 on an isoparametric annulus mesh).
///
/// Analytic check (Jackson 1999, "Classical Electrodynamics", §1.13 / Pozar 2012, Table 2.1):
/// $V(r) = V_0 \ln(r_o/r) / \ln(r_o/r_i)$ and $C' = 2\pi\varepsilon_0\varepsilon_r / \ln(r_o/r_i)$.
/// With r_i = 0.45 mm, r_o = 1.47 mm: V(0.9 mm) = 0.41446 V, C' = 105.74 pF/m, electrode charges
/// ±105.74 pC per metre of cable.
pub fn build() -> Project {
    let mut b = B::new(
        "Coaxial cable electrostatics - potential and capacitance per metre",
        "Cross-section of a coaxial cable: inner conductor radius 0.45 mm at 1 V, shield radius 1.47 mm at 0 V, \
polyethylene dielectric eps_r = 2.25, solved for the potential with -div(eps grad V) = 0 (PDE Field 2D, Electrostatics, \
quadratic triangles mapped onto the exact circles, Static study, 1 m depth). \
Analytic check: V(r) = V0 ln(ro/r)/ln(ro/ri), so V = 0.41446 V at the probe r = 0.9 mm, and the capacitance \
C' = 2 pi eps0 eps_r / ln(ro/ri) = 105.74 pF/m: the metrics 'charge inner' = +105.74 pC, 'charge outer' = -105.74 pC \
and 'capacitance inner-outer' = 105.74 pF agree to better than 0.01 %.",
    );
    let diel = b.add("fe_solid", "Dielectric", 140.0, 200.0, &[("element", ch("Tetra 10 (corotational)"))]);
    b.set_geom_mesh(
        diel,
        solid_box_asset([-1.47e-3, -1.47e-3, 0.0], [1.47e-3, 1.47e-3, 2.94e-3], vec![all_iface("domain")], 1.0e-3),
        ElemShape::Tet10,
        1.0e-3,
        1.0e-3,
        1.3,
    );
    let vsrc = b.add("el_vsource", "InnerConductor", 340.0, 60.0, &[("wave", ch("DC")), ("dc", n(1.0))]);
    let gnd = b.add("el_ground", "ShieldGround", 520.0, 60.0, &[]);
    let pde = b.add(
        "pde_field_2d",
        "Coax",
        380.0,
        200.0,
        &[
            ("shape", ch("Annulus")),
            ("r_in", n(0.45e-3)),
            ("r_out", n(1.47e-3)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.05e-3)),
            ("physics", ch("Electrostatics")),
            ("c", txt("2.25")),
            ("bc_inner", ch("Dirichlet")),
            ("inner_val", txt("1")),
            ("bc_outer", ch("Dirichlet")),
            ("outer_val", txt("0")),
            ("probe", v3(0.9e-3, 0.0, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    b.con(pde, "part", diel, "domain");
    b.con(vsrc, "p", pde, "elec");
    b.con(vsrc, "n", gnd, "p");
    b.note(140.0, 320.0, "Inner conductor 1 V, shield 0 V, eps_r = 2.25. V(r) = ln(ro/r)/ln(ro/ri); C' = 2·pi·eps0·eps_r/ln(ro/ri) = 105.74 pF/m.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
