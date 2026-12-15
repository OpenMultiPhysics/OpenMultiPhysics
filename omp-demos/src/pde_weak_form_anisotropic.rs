#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Steady conduction across a unidirectional carbon-fibre laminate section (0.4 m × 0.1 m, fibres along
/// x: k_x = 7 W/(m·K), through the thickness k_y = 0.7 W/(m·K)) typed as a weak form
/// (`pde_field_2d`, physics "Weak form (expression)": `7*ux*vx + 0.7*uy*vy`), a tensor conductivity the
/// scalar coefficient form cannot express.
///
/// Analytic check (separation of variables for −∇·(K∇T) = 0, K = diag(k_x, k_y)): with the top edge at
/// T₀ + ΔT sin(πx/L) and the others at T₀, T = T₀ + ΔT sin(πx/L) sinh(λy)/sinh(λH), λ = (π/L)√(k_x/k_y)
/// = 24.836 1/m, so T(L/2, H/2) = 313.331 K (an isotropic k = 7 W/(m·K) would give 323.189 K), and the
/// heat flows per metre of depth are k_y ΔT λ coth(λH) · 2L/π = 224.463 W in through the top, k_y ΔT λ / sinh(λH) ·
/// 2L/π = 37.199 W out through the bottom and 93.632 W out through each side. The nodal (reaction) fluxes give the
/// bottom value accurately (zero flux density at its corners); the top and side groups share the two top corner
/// nodes, where the side flux density peaks, which moves about 1 % between them at h = 0.01 m.
/// Prototype (scratch `sipg_plate.py`, the same tensor problem): P2, h = 0.01 m reproduces the centre
/// value to 1e-5 K.
pub fn build() -> Project {
    let mut b = B::new(
        "Anisotropic laminate conduction - custom weak form",
        "Steady heat conduction across a 0.4 m x 0.1 m unidirectional carbon-fibre laminate section with the fibres along x \
(k_x = 7 W/(m K), k_y = 0.7 W/(m K) through the thickness). The tensor conductivity is typed as the weak form \
7*ux*vx + 0.7*uy*vy (PDE Field 2D, physics 'Weak form (expression)': integrand of the Galerkin residual, u = T, v = test function). \
Left, right and bottom edges at 300 K, top edge at 300 + 50 sin(pi x / 0.4) K. Analytic check (separation of variables): \
T = 300 + 50 sin(pi x/L) sinh(lambda y)/sinh(lambda H) with lambda = (pi/L) sqrt(k_x/k_y) = 24.836 1/m, so 'u probe' at the centre \
(0.2, 0.05) m is 313.331 K (an isotropic k = 7 W/(m K) would give 323.189 K). Heat flows per metre of depth: 224.46 W in through the top \
(k_y 50 lambda coth(lambda H) 2L/pi), 'inflow bottom' = -37.20 W (k_y 50 lambda / sinh(lambda H) 2L/pi) and 93.63 W out through each side; \
the nodal fluxes split the two top corner nodes between the top and side groups, so those two agree to about 1 %, the bottom one closely.",
    );
    let part = b.add("fe_solid", "CfrpSection", 140.0, 160.0, &[("physics", ch("Thermal (multiphysics)")), ("k", n(7.0))]);
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [0.4, 0.1, 0.05], vec![all_iface("domain")], 0.05),
        ElemShape::Tet4,
        0.05,
        0.05,
        1.3,
    );
    let sink = b.add("th_temperature", "EdgeTemp", 380.0, 310.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let mut params: Vec<(&str, Value)> = vec![
        ("shape", ch("Rectangle")),
        ("lx", n(0.4)),
        ("ly", n(0.1)),
        ("element", ch("P2 (Tri6)")),
        ("h", n(0.01)),
        ("physics", ch("Weak form (expression)")),
        ("weak_form", txt("7*ux*vx + 0.7*uy*vy")),
        ("probe", v3(0.2, 0.05, 0.0)),
        ("depth", n(1.0)),
    ];
    for (bc, val, v) in [("bc_left", "left_val", "300"), ("bc_right", "right_val", "300"), ("bc_bottom", "bottom_val", "300"), ("bc_top", "top_val", "300 + 50*sin(pi*x/0.4)")] {
        params.push((bc, ch("Dirichlet")));
        params.push((val, txt(v)));
    }
    let pde = b.add("pde_field_2d", "Laminate", 380.0, 160.0, &params);
    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", sink, "node");
    b.note(260.0, 50.0, "CFRP section 0.4 m x 0.1 m, k_x = 7, k_y = 0.7 W/(m K) as weak form 7*ux*vx + 0.7*uy*vy. Centre: 313.331 K; heat out through the bottom 37.20 W/m.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
