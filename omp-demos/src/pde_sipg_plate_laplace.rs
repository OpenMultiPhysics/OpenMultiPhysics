#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Steady conduction in a stainless-steel plate (0.4 m × 0.2 m, k = 15 W/(m·K)) with three edges at
/// 300 K and a sinusoidal temperature on the top edge, solved with the symmetric interior-penalty
/// discontinuous Galerkin scheme (`pde_field_2d`, scheme "SIPG discontinuous Galerkin", broken P2).
///
/// Analytic check (separation of variables, Incropera et al. 2007, *Fundamentals of Heat and Mass
/// Transfer*, §4.2, eq. 4.19 with a single sine mode): T = T₀ + ΔT sin(πx/L) sinh(πy/L) / sinh(πH/L),
/// so T(L/2, H/2) = 300 + 50 · sinh(π/4)/sinh(π/2) = 318.874 K, and the heat entering through the
/// top edge per metre of depth is k ΔT (π/L) coth(πH/L) · 2L/π = 100 k coth(π/2) = 1635.50 W, which
/// leaves through the other three edges (SIPG fluxes are locally conservative: balance error ~1e-12).
/// Prototype (scratch `sipg_plate.py`, same scheme, η = 3): P2, h = 0.02 m: T error 2e-4 K, top flux
/// error 7e-5 relative; P1, h = 0.02 m: 0.044 K and 2e-3.
pub fn build() -> Project {
    let mut b = B::new(
        "Plate with a sinusoidal edge temperature - SIPG discontinuous Galerkin",
        "Steady heat conduction in a 0.4 m x 0.2 m stainless-steel plate (k = 15 W/(m K)): left, right and bottom edges at 300 K, \
top edge at T = 300 + 50 sin(pi x / 0.4) K. Discretized with the symmetric interior-penalty discontinuous Galerkin method \
(PDE Field 2D, scheme 'SIPG discontinuous Galerkin', quadratic polynomials per triangle, penalty factor 3). \
Analytic check (separation of variables): T = 300 + 50 sin(pi x/L) sinh(pi y/L)/sinh(pi H/L), so 'T probe' at the centre \
(0.2, 0.1) m is 318.874 K; the 'heat inflow top' is 100 k coth(pi/2) = 1635.50 W per metre of depth and the left, right and bottom \
inflows add up to -1635.50 W (the SIPG boundary fluxes conserve energy to round-off: 'balance error' about 1e-12). \
Switch the scheme to Continuous Galerkin to compare: both converge to the same field, the dG one with small jumps between cells.",
    );
    let part = b.add("fe_solid", "SteelPlate", 140.0, 160.0, &[("physics", ch("Thermal (multiphysics)")), ("k", n(15.0))]);
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [0.4, 0.2, 0.05], vec![all_iface("domain")], 0.05),
        ElemShape::Tet4,
        0.05,
        0.05,
        1.3,
    );
    let sink = b.add("th_temperature", "EdgeTemp", 380.0, 310.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let mut params: Vec<(&str, Value)> = vec![
        ("shape", ch("Rectangle")),
        ("lx", n(0.4)),
        ("ly", n(0.2)),
        ("element", ch("P2 (Tri6)")),
        ("h", n(0.02)),
        ("physics", ch("Heat conduction")),
        ("c", txt("15")),
        ("a", txt("0")),
        ("f", txt("0")),
        ("scheme", ch("SIPG discontinuous Galerkin")),
        ("dg_eta", n(3.0)),
        ("probe", v3(0.2, 0.1, 0.0)),
        ("depth", n(1.0)),
    ];
    for (bc, val, v) in [("bc_left", "left_val", "300"), ("bc_right", "right_val", "300"), ("bc_bottom", "bottom_val", "300"), ("bc_top", "top_val", "300 + 50*sin(pi*x/0.4)")] {
        params.push((bc, ch("Dirichlet")));
        params.push((val, txt(v)));
    }
    let pde = b.add("pde_field_2d", "Plate", 380.0, 160.0, &params);
    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", sink, "node");
    b.note(260.0, 50.0, "Steel plate 0.4 m x 0.2 m, top edge 300 + 50 sin(pi x/0.4) K, other edges 300 K. Centre: 318.874 K; top heat inflow 1635.50 W/m.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
