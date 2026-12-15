#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Two thermo-elastic bars heated (or cooled) through the heat network over time: one free to expand, one clamped
/// at both ends.
///
/// Each bar (aluminium, 0.4 m x 20 mm x 20 mm, heat capacity C = rho c_p V = 388.8 J/K) exchanges heat with a lumped
/// node of the same capacity through a conductance G = 2 W/K on its painted top face. The node starts at the case
/// parameter `t_node` (400 K or 200 K), the bar at 300 K, so the pair settles at the energy-weighted mean
/// (350 K or 250 K) with the time constant 1 / (G (1/C_node + 1/C_bar)) = 97.2 s. With Poisson's ratio 0 the axial
/// strain is one-dimensional: the free end of the clamped-free bar moves by u = alpha integral(T - T0) dx
/// = alpha L (T_mean - T0) at every time, and the clamped bar carries N = -E A alpha (T_mean - T0)
/// (sigma = -E alpha dT = -80.5 MPa for dT = 50 K).
pub fn build() -> Project {
    let (l, w) = (0.4, 0.02);
    let mut b = B::new(
        "Thermo-elastic bars heated through the heat network - free expansion and clamped thermal stress (cases)",
        "Two aluminium bars (0.4 m x 20 mm x 20 mm, E = 70 GPa, nu = 0, alpha = 23e-6 /K, k = 200 W/(m K), rho = 2700 kg/m^3, c_p = 900 J/(kg K), \
heat capacity C = 388.8 J/K, thermo-elastic multiphysics part, Hexa 8) start at 300 K. Each is joined through a Conduction of 2 W/K to the painted \
top face by a lumped Thermal Mass of the same capacity, which starts at the case parameter [t_node]: 400 K ('Node hotter') or 200 K ('Part hotter', the heat \
flows from the part into the node and the bar shrinks). One bar is clamped at x = 0 only, the other at both ends. The pair settles at the energy-weighted \
mean temperature 350 K (250 K) with the time constant 1 / (G (1/C_node + 1/C_bar)) = 97.2 s; the run covers eight of them (Transient, implicit Euler, 20 s steps). \
Analytic check (Poisson's ratio 0 makes the axial strain one-dimensional): the free end of the free bar moves by u = alpha L (T_mean - T0) at every output time, \
i.e. 0.46 mm at the end (sign follows the temperature change); the clamped bar cannot expand, so each support carries |F_x| = E A alpha (T_mean - T0) \
= 32.2 kN (stress -80.5 MPa, compression when heated, tension when cooled). Energy balance across the heat interface: C_node (T_node - T_node,0) + C_bar (T_mean - 300 K) = 0 \
up to the open energy debt of the last staggered step.",
    );
    let make_bar = |b: &mut B, name: &str, x: f32, y: f32| -> u32 {
        let bar = b.add(
            "fe_solid",
            name,
            x,
            y,
            &[
                ("physics", ch("Thermo-elastic (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("rho", n(2700.0)),
                ("cp", n(900.0)),
                ("k", n(200.0)),
                ("E", n(70.0e9)),
                ("nu", n(0.0)),
                ("alpha", n(23.0e-6)),
                ("T0", n(300.0)),
                ("gravity", Value::Bool(false)),
            ],
        );
        b.set_geom_mesh(
            bar,
            solid_box_asset(
                [0.0; 3],
                [l, w, w],
                vec![plane_iface("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]), plane_iface("top", [0.0, 0.0, w], [0.0, 0.0, 1.0])],
                0.01,
            ),
            ElemShape::Hex8,
            0.01,
            0.01,
            1.3,
        );
        bar
    };
    let node_attrs = || vec![("c", n(388.8)), ("T0", Value::Param("t_node".into()))];
    let link_attrs = || vec![("mode", ch("Thermal conductance")), ("g", n(2.0))];

    let free_node = b.add("th_mass", "FreeNode", 80.0, 100.0, &node_attrs());
    let free_link = b.add("th_conduction", "FreeLink", 260.0, 100.0, &link_attrs());
    let free = make_bar(&mut b, "FreeBar", 480.0, 100.0);
    let free_clamp = b.add("fixed_support", "FreeClamp", 700.0, 100.0, &[]);
    b.con(free_link, "a", free_node, "node");
    b.con(free_link, "b", free, "top");
    b.con(free_clamp, "to", free, "x0");

    let clamp_node = b.add("th_mass", "ClampedNode", 80.0, 320.0, &node_attrs());
    let clamp_link = b.add("th_conduction", "ClampedLink", 260.0, 320.0, &link_attrs());
    let clamped = make_bar(&mut b, "ClampedBar", 480.0, 320.0);
    let clamp_a = b.add("fixed_support", "ClampA", 700.0, 260.0, &[]);
    let clamp_b = b.add("fixed_support", "ClampB", 700.0, 380.0, &[]);
    b.con(clamp_link, "a", clamp_node, "node");
    b.con(clamp_link, "b", clamped, "top");
    b.con(clamp_a, "to", clamped, "x0");
    b.con(clamp_b, "to", clamped, "x1");

    b.note(260.0, 20.0, "Heat network drives the bars: u = alpha L dT (free), |F| = E A alpha dT (clamped).");
    b.p.cases.cases = vec![Case { name: "Node hotter".into(), active: true }, Case { name: "Part hotter".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "t_node".into(), unit: "K".into(), description: "initial temperature of the lumped nodes".into(), values: vec![400.0, 200.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 800.0;
    s.dt = 20.0;
    s.out_dt = 20.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    // residuals of the heat equation are in W: the default absolute tolerance is never met
    s.tol = 1e-3;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
