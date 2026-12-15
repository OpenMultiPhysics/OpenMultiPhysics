#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Transient cooling of a square aluminium bar cross-section (0.1 m × 0.1 m, initially 400 K,
/// surface held at 300 K) with the coefficient-form PDE component (`pde_field_2d`, Heat
/// conduction, Lagrange P2, BDF2 time stepping).
///
/// Analytic check (Carslaw & Jaeger 1959, "Conduction of Heat in Solids", §6.3, product of the
/// slab solutions): $T(L/2, L/2, t) = T_s + \Delta T \sum_{m,n\ \mathrm{odd}} \frac{16}{\pi^2 m n}
/// \sin\frac{m\pi}{2}\sin\frac{n\pi}{2} e^{-\alpha\pi^2(m^2+n^2)t/L^2}$ with
/// α = k/(ρc_p) = 237/(2700·897) = 9.786e-5 m²/s: T_centre = 323.49 K at t = 10 s, 303.40 K at 20 s,
/// 300.49 K at 30 s; slowest decay rate 2απ²/L² = 0.19316 1/s (time constant 5.177 s).
pub fn build() -> Project {
    let mut b = B::new(
        "Square bar cooling - transient 2D heat conduction",
        "Cross-section of a 0.1 m x 0.1 m aluminium bar (k = 237 W/(m K), rho = 2700 kg/m^3, cp = 897 J/(kg K)) at 400 K whose \
surface is held at 300 K from t = 0, solved with rho cp dT/dt = div(k grad T) (PDE Field 2D, Heat conduction, quadratic \
triangles, BDF2 steps of 0.1 s). Analytic check (separation of variables, double Fourier series): the centre temperature \
'T probe' is 323.49 K at t = 10 s, 303.40 K at 20 s and 300.49 K at 30 s; the 'heat inflow' channels are negative \
(heat leaves through the four sides) and their sum equals the rate of change of 'heat content' (energy balance). \
Switch the study to Modal for the decay rates alpha pi^2 (m^2 + n^2)/L^2 = 0.19316, 0.48291 (twice), 0.77265 1/s.",
    );
    let part = b.add(
        "fe_solid",
        "AlBar",
        140.0,
        160.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(237.0)),
            ("rho", n(2700.0)),
            ("cp", n(897.0)),
            ("T0", n(400.0)),
        ],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [0.1, 0.1, 0.1], vec![all_iface("domain")], 0.025),
        ElemShape::Tet4,
        0.025,
        0.025,
        1.3,
    );
    let sink = b.add("th_temperature", "SurfaceTemp", 380.0, 310.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let mut params: Vec<(&str, Value)> = vec![
        ("shape", ch("Rectangle")),
        ("lx", n(0.1)),
        ("ly", n(0.1)),
        ("element", ch("P2 (Tri6)")),
        ("h", n(0.005)),
        ("physics", ch("Heat conduction")),
        ("c", txt("237")),
        ("da", txt("2700*897")),
        ("f", txt("0")),
        ("u0", txt("400")),
        ("probe", v3(0.05, 0.05, 0.0)),
        ("depth", n(1.0)),
    ];
    let keys = [("bc_left", "left_val"), ("bc_right", "right_val"), ("bc_bottom", "bottom_val"), ("bc_top", "top_val")];
    for (bc, val) in keys {
        params.push((bc, ch("Dirichlet")));
        params.push((val, txt("300")));
    }
    let pde = b.add("pde_field_2d", "Bar", 380.0, 160.0, &params);
    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", sink, "node");
    b.note(260.0, 50.0, "Aluminium bar section 0.1 m x 0.1 m, 400 K initially, sides held at 300 K. Centre: 323.49 K at 10 s, 303.40 K at 20 s.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 30.0;
    s.dt = 0.1;
    s.out_dt = 1.0;
    s.n_modes = 6;
    b.p
}
