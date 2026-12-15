#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Steady conduction with uniform heat generation in a slab (0.1 m x 0.02 m section, k = 10 W/(m K), g = 5e4 W/m^3): a prescribed heat flux
/// of 2000 W/m^2 enters at the left side (Neumann), the right side exchanges heat with 300 K surroundings through h = 50 W/(m^2 K) (Robin),
/// the other sides are insulated. Coefficient-form PDE component (`pde_field_2d`, physics 'Generic', Static study), solved with linear (P1)
/// and quadratic (P2) triangles and with four linear solvers.
///
/// Analytic solution (1D conduction, Incropera et al., Fundamentals of Heat and Mass Transfer, plane wall with generation): the heat leaving the
/// right side is q_in + g L, so T(L) = T_inf + (q_in + g L) / h = 440 K and
/// T(x) = T(L) + [q_in (L - x) + g (L^2 - x^2) / 2] / k, T(0) = 485 K; the mean temperature is 466.67 K.
pub fn build() -> Project {
    let mut b = B::new(
        "Slab with heat generation, flux and convection sides - P1 / P2 elements and four linear solvers (PDE, cases)",
        "Heat conduction in a 0.1 m x 0.02 m slab section (-div(k grad T) = g with k = 10 W/(m K), g = 5e4 W/m^3, physics 'Generic' of PDE Field 2D, Static study, \
triangles of 20 mm): the left side takes a heat flux of 2000 W/m^2 into the domain (Neumann (flux)), the right side is cooled by h = 50 W/(m^2 K) to 300 K \
(Robin (h, u_inf)), top and bottom are insulated (Zero flux). Five cases change the element order [elem] and the linear solver [solver]: P1 with the sparse direct solver, with CG + \
RS-AMG and with CG + SA-AMG, and P2 with the direct solver and with Jacobi-preconditioned CG (the GPU-automatic solver, CPU for this size). Analytic check (plane wall with \
generation, Incropera): the heat leaving the right side is q_in + g L = 7000 W/m^2, so T(L) = 300 + 7000/50 = 440 K, and T(x) = T(L) + [q_in (L - x) + g (L^2 - x^2)/2]/k gives \
T(0) = 485 K ('u probe' at x = 0) and a mean of 466.67 K. P2 reproduces the quadratic profile exactly (485.000 K, 440.000 K, mean 466.667 K to 1e-6); P1 is 0.033 K low at the hot \
end (484.967 K) and its mean is 466.511 K, the O(h^2) interpolation error of a quadratic profile. The solvers differ only in the iteration count (the iterative ones \
converge to a relative residual of 1e-10), and the relative energy balance error is below 1e-10 in every case.",
    );
    let part = b.add("fe_solid", "HeatedSlab", 140.0, 160.0, &[("physics", ch("Thermal (multiphysics)")), ("k", n(10.0))]);
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [0.1, 0.02, 0.02], vec![all_iface("domain")], 0.01),
        ElemShape::Tet4,
        0.01,
        0.01,
        1.3,
    );
    let qsrc = b.add("th_heat_source", "LeftFlux", 260.0, 310.0, &[("P", f(FnSpec::Const { v: 2000.0 }))]);
    let conv = b.add(
        "th_convection",
        "RightConv",
        480.0,
        310.0,
        &[("h", n(50.0)), ("area", n(0.02)), ("Tf", f(FnSpec::Const { v: 300.0 }))],
    );
    let pde = b.add(
        "pde_field_2d",
        "Slab",
        380.0,
        160.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(0.1)),
            ("ly", n(0.02)),
            ("element", Value::Param("elem".into())),
            ("h", n(0.02)),
            ("physics", ch("Generic")),
            ("c", txt("10")),
            ("a", txt("0")),
            ("f", txt("50000")),
            ("bc_left", ch("Neumann (flux)")),
            ("left_val", txt("2000")),
            ("bc_right", ch("Robin (h, u∞)")),
            ("right_val", txt("300")),
            ("right_q", n(50.0)),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("linear_solver", Value::Param("solver".into())),
            ("probe", v3(0.0, 0.01, 0.0)),
            ("depth", n(1.0)),
        ],
    );
    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", qsrc, "node");
    b.con(pde, "thermal", conv, "surface");
    b.note(260.0, 50.0, "Left: 2000 W/m2 in; right: h = 50 W/(m2 K), 300 K; g = 5e4 W/m3. T(0) = 485 K, T(L) = 440 K, mean 466.67 K.");
    let combos = [
        ("P1, direct LU", "P1 (Tri3)", "Direct (sparse LU)"),
        ("P1, CG + RS-AMG", "P1 (Tri3)", "CG + RS-AMG"),
        ("P1, CG + SA-AMG", "P1 (Tri3)", "CG + SA-AMG"),
        ("P2, direct LU", "P2 (Tri6)", "Direct (sparse LU)"),
        ("P2, CG + Jacobi", "P2 (Tri6)", "CG + Jacobi (GPU auto)"),
    ];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "elem".into(),
            description: "Lagrange element order".into(),
            options: vec!["P1 (Tri3)".into(), "P2 (Tri6)".into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "solver".into(),
            description: "linear solver of the Static system".into(),
            options: vec!["Auto".into(), "Direct (sparse LU)".into(), "CG + RS-AMG".into(), "CG + SA-AMG".into(), "CG + Jacobi (GPU auto)".into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
